//! Starts Orthanc and the Python service when they aren't running, hidden,
//! and has them closed with Argus, even after a crash: by Windows itself, or
//! on a Mac by a small watcher.

use std::fs::{self, File};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

const ORTHANC: u16 = 8042;
const SERVICE: u16 = 8000;
// the first start after a reboot imports torch from a cold disk
const PATIENCE: Duration = Duration::from_secs(180);

/// What Argus started, so only that is stopped.
struct Started {
    orthanc: bool,
    _job: Option<job::Job>,
}

static STARTED: OnceLock<Started> = OnceLock::new();

fn open(port: u16) -> bool {
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&address, Duration::from_millis(300)).is_ok()
}

fn answers(url: &str) -> bool {
    ureq::get(url).timeout(Duration::from_secs(2)).call().is_ok()
}

fn ready() -> bool {
    answers(&format!("http://127.0.0.1:{SERVICE}/health")) && answers(&format!("http://127.0.0.1:{ORTHANC}/system"))
}

// the installed copy carries its own Python; a checkout has the venv
const PYTHONS: [&str; 3] = ["python/python.exe", ".venv/Scripts/python.exe", ".venv/bin/python"];

fn python(root: &Path) -> Option<PathBuf> {
    PYTHONS.iter().map(|p| root.join(p)).find(|p| p.is_file())
}

/// The project folder: above the program, or where the shortcut starts it.
fn root() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    let places = exe.iter().flat_map(|e| e.ancestors().skip(1).map(Path::to_path_buf));
    places
        .chain(std::env::current_dir().ok())
        .find(|p| p.join("services/ai/app/main.py").is_file() && python(p).is_some())
}

fn start(root: &Path, log: &str, args: &[&str]) -> Result<Child> {
    let logs = root.join(".tooling/logs");
    fs::create_dir_all(&logs)?;
    let out = File::create(logs.join(log))?;
    let mut command = Command::new(python(root).context("no Python in the Argus folder")?);
    command
        .args(args)
        .current_dir(root)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(out.try_clone()?)
        .stderr(out);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // a console with no window: job subprocesses inherit it, so none flash up
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(unix)]
    {
        // a group of its own, so whatever it starts can be stopped with it
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
    }
    Ok(command.spawn()?)
}

fn tail(root: &Path, log: &str) -> String {
    let text = fs::read_to_string(root.join(".tooling/logs").join(log)).unwrap_or_default();
    text.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string()
}

/// Make sure both are answering, starting what is missing.
pub fn ensure(stage: impl Fn(&str)) -> Result<()> {
    if ready() {
        return Ok(());
    }
    let root = root().context("Argus could not find its folder. Start it from the desktop shortcut.")?;
    let job = job::Job::new();

    let mut children = vec![];
    let orthanc = !open(ORTHANC);
    if orthanc {
        children.push(("orthanc.log", "Orthanc", start(&root, "orthanc.log", &["scripts/run_orthanc.py"])?));
    }
    if !open(SERVICE) {
        let args = ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--app-dir", "services/ai"];
        children.push(("service.log", "The Argus service", start(&root, "service.log", &args)?));
    }
    if let Some(job) = &job {
        for (_, _, child) in &children {
            job.add(child);
        }
    }
    let _ = STARTED.set(Started { orthanc, _job: job });

    stage("Starting Argus. The first start after switching on can take a minute or two.");
    let since = Instant::now();
    while since.elapsed() < PATIENCE {
        if ready() {
            return Ok(());
        }
        for (log, name, child) in &mut children {
            if let Ok(Some(_)) = child.try_wait() {
                bail!("{name} stopped: {} (log in .tooling/logs/{log})", tail(&root, log));
            }
        }
        thread::sleep(Duration::from_millis(500));
    }
    bail!("Argus's service did not answer within {} s (logs in .tooling/logs)", PATIENCE.as_secs())
}

/// Let Orthanc close its database itself; the job takes care of the rest.
pub fn stop() {
    let Some(started) = STARTED.get() else { return };
    if started.orthanc {
        let shutdown = ureq::post(&format!("http://127.0.0.1:{ORTHANC}/tools/shutdown")).timeout(Duration::from_secs(2));
        if shutdown.call().is_ok() {
            let since = Instant::now();
            while open(ORTHANC) && since.elapsed() < Duration::from_secs(5) {
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

#[cfg(windows)]
mod job {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
    };

    /// Everything in it is killed when its last handle closes, which
    /// Windows does when Argus exits however it exits.
    pub struct Job(HANDLE);

    // only a handle, used from whichever thread
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    impl Job {
        pub fn new() -> Option<Job> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let size = size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32;
                let ok = SetInformationJobObject(job, JobObjectExtendedLimitInformation, (&raw const info).cast(), size);
                (ok != 0).then_some(Job(job))
            }
        }

        pub fn add(&self, child: &Child) -> bool {
            unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle() as HANDLE) != 0 }
        }
    }
}

#[cfg(not(windows))]
mod job {
    use std::process::{Child, Command, Stdio};

    // Cmd+Q ends Argus without coming back from the window's loop, so
    // something outside it has to do the stopping
    const WATCH: &str = r#"while kill -0 "$1" 2>/dev/null; do sleep 1; done; kill -TERM "-$2" 2>/dev/null"#;

    pub struct Job;

    impl Job {
        pub fn new() -> Option<Job> {
            Some(Job)
        }

        /// Stop the child, and what it started, once Argus is gone.
        pub fn add(&self, child: &Child) -> bool {
            let mut watcher = Command::new("/bin/sh");
            watcher.args(["-c", WATCH, "argus-watch", &std::process::id().to_string(), &child.id().to_string()]);
            watcher.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
            // not in Argus's group, or Ctrl+C in the terminal would end it too
            #[cfg(unix)]
            std::os::unix::process::CommandExt::process_group(&mut watcher, 0);
            watcher.spawn().is_ok()
        }
    }
}
