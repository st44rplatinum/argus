//! The system's folder picker.

use std::path::PathBuf;

/// Ask for a folder. `owner` is the window it belongs to; None if cancelled.
#[cfg(windows)]
pub fn pick(owner: isize, title: &str) -> Option<PathBuf> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize,
    };
    use windows::Win32::UI::Shell::{FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog, SIGDN_FILESYSPATH};
    use windows::core::HSTRING;

    unsafe {
        let started = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let picked = (|| -> windows::core::Result<String> {
            let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            dialog.SetOptions(dialog.GetOptions()? | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM)?;
            dialog.SetTitle(&HSTRING::from(title))?;
            // cancelling comes back as an error
            dialog.Show(Some(HWND(owner as _)))?;
            let path = dialog.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
            let text = path.to_string();
            CoTaskMemFree(Some(path.0 as _));
            Ok(text?)
        })();
        if started {
            CoUninitialize();
        }
        picked.ok().map(PathBuf::from)
    }
}

#[cfg(not(windows))]
pub fn pick(_: isize, title: &str) -> Option<PathBuf> {
    // the title goes in as an argument, never as part of the script
    let script = [
        "on run argv",
        "try",
        "activate",
        "end try",
        "POSIX path of (choose folder with prompt (item 1 of argv))",
        "end run",
    ];
    let mut command = std::process::Command::new("osascript");
    for line in script {
        command.args(["-e", line]);
    }
    let out = command.arg(title).output().ok()?;
    let path = String::from_utf8(out.stdout).ok()?;
    // cancelling ends it with an error and no path
    let path = path.trim_end_matches('\n');
    (out.status.success() && !path.is_empty()).then(|| PathBuf::from(path))
}
