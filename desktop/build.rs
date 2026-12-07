fn main() {
    // the Slint compiler recurses deeply and Windows gives the main thread 1 MB
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| slint_build::compile("ui/app.slint").expect("Slint build failed"))
        .unwrap()
        .join()
        .unwrap();
}
