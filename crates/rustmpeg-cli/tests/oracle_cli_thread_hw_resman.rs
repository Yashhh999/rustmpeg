use rustmpeg_cli::ffmpeg_hw::{
    av_hwdevice_find_type_by_name, av_hwdevice_get_type_name, device_creation_failed_message,
    invalid_device_spec_message, parse_hw_device_string, AVHWDeviceType, HwDeviceRegistry,
    AV_HWDEVICE_TYPE_NONE,
};
use rustmpeg_cli::resman::{FfResourceDefinition, FfResourceId, ResourceManager};
use rustmpeg_cli::thread_queue::{ThreadQueue, ThreadQueueType, THREAD_QUEUE_FLAG_NO_BLOCK};
use rustmpeg_util::{averror, AVERROR_EOF};

const EAGAIN: i32 = averror(11);
const EINVAL: i32 = averror(22);

#[test]
fn thread_queue_send_receive_and_finish() {
    let tq = ThreadQueue::<i32>::alloc(2, 2, ThreadQueueType::Frames).unwrap();

    tq.send(0, 10).unwrap();
    tq.send(1, 20).unwrap();
    tq.send(0, 11).unwrap();

    let (r0, s0) = tq.receive(0);
    assert_eq!(s0, 0);
    assert_eq!(r0.unwrap(), 10);

    let (r1, s1) = tq.receive(0);
    assert_eq!(s1, 1);
    assert_eq!(r1.unwrap(), 20);

    let (r2, s2) = tq.receive(0);
    assert_eq!(s2, 0);
    assert_eq!(r2.unwrap(), 11);

    // empty now -> EAGAIN when nonblocking
    let (r3, s3) = tq.receive(THREAD_QUEUE_FLAG_NO_BLOCK);
    assert_eq!(s3, -1);
    assert_eq!(r3.unwrap_err(), EAGAIN);

    // finish stream 0: first receive returns EOF for stream 0 once
    tq.send_finish(0);
    let (r4, s4) = tq.receive(0);
    assert_eq!(s4, 0);
    assert_eq!(r4.unwrap_err(), AVERROR_EOF);

    // further reads from finished stream 0 are skipped; stream 1 still open but empty
    let (r5, s5) = tq.receive(THREAD_QUEUE_FLAG_NO_BLOCK);
    assert_eq!(s5, -1);
    assert_eq!(r5.unwrap_err(), EAGAIN);

    tq.send_finish(1);
    let (r6, s6) = tq.receive(0);
    assert_eq!(s6, 1);
    assert_eq!(r6.unwrap_err(), AVERROR_EOF);

    // all streams drained and finished -> queue EOF
    let (r7, s7) = tq.receive(0);
    assert_eq!(s7, -1);
    assert_eq!(r7.unwrap_err(), AVERROR_EOF);
}

#[test]
fn thread_queue_receive_finish_blocks_sender() {
    let tq = ThreadQueue::<i32>::alloc(1, 1, ThreadQueueType::Packets).unwrap();
    tq.send(0, 1).unwrap();
    tq.receive_finish(0);
    // sending after receive-finish gives EOF and marks send-finished
    let err = tq.send(0, 2).unwrap_err();
    assert_eq!(err.0, AVERROR_EOF);
    assert_eq!(err.1, 2);
    // subsequent send sees FINISHED_SEND
    let err2 = tq.send(0, 3).unwrap_err();
    assert_eq!(err2.0, EINVAL);
    assert_eq!(err2.1, 3);
}

#[test]
fn thread_queue_choke_unblocks_with_eagain() {
    let tq = ThreadQueue::<i32>::alloc(1, 2, ThreadQueueType::Frames).unwrap();
    tq.send(0, 7).unwrap();
    tq.choke(true);
    let (r, s) = tq.receive(THREAD_QUEUE_FLAG_NO_BLOCK);
    assert_eq!(s, -1);
    assert_eq!(r.unwrap_err(), EAGAIN);
    tq.choke(false);
    let (r2, s2) = tq.receive(THREAD_QUEUE_FLAG_NO_BLOCK);
    assert_eq!(s2, 0);
    assert_eq!(r2.unwrap(), 7);
}

#[test]
fn thread_queue_cross_thread_basic() {
    use std::sync::Arc;
    use std::thread;
    let tq = Arc::new(ThreadQueue::<u32>::alloc(1, 2, ThreadQueueType::Frames).unwrap());
    let tq2 = tq.clone();
    let prod = thread::spawn(move || {
        for i in 0..5 {
            tq2.send(0, i).unwrap();
        }
        tq2.send_finish(0);
    });
    let mut got = Vec::new();
    loop {
        let (r, s) = tq.receive(0);
        match r {
            Ok(v) => {
                assert_eq!(s, 0);
                got.push(v);
            }
            Err(e) if e == AVERROR_EOF && s == 0 => break,
            Err(e) if e == AVERROR_EOF && s == -1 => break,
            Err(e) => panic!("unexpected err {e} stream {s}"),
        }
    }
    prod.join().unwrap();
    assert_eq!(got, vec![0, 1, 2, 3, 4]);
}

#[test]
fn hwdevice_name_and_type_lookup() {
    assert_eq!(av_hwdevice_get_type_name(AVHWDeviceType::Cuda), "cuda");
    assert_eq!(av_hwdevice_get_type_name(AVHWDeviceType::D3d11va), "d3d11va");
    assert_eq!(av_hwdevice_find_type_by_name("vaapi"), AVHWDeviceType::Vaapi);
    assert_eq!(av_hwdevice_find_type_by_name("nope"), AV_HWDEVICE_TYPE_NONE);
}

#[test]
fn hwdevice_default_name_and_registry() {
    let mut reg = HwDeviceRegistry::new();
    assert_eq!(reg.hw_device_default_name(AVHWDeviceType::Cuda).as_deref(), Some("cuda0"));
    let idx = reg.hw_device_init_from_type_parsed(AVHWDeviceType::Cuda, None).unwrap();
    assert_eq!(reg.hw_devices[idx].name, "cuda0");
    assert_eq!(reg.hw_device_default_name(AVHWDeviceType::Cuda).as_deref(), Some("cuda1"));

    assert!(reg.hw_device_get_by_name("cuda0").is_some());
    assert!(reg.hw_device_get_by_name("cuda1").is_none());
    let only = reg.hw_device_get_by_type(AVHWDeviceType::Cuda).unwrap();
    assert_eq!(only.name, "cuda0");
}

#[test]
fn hwdevice_parse_string_forms() {
    let mut reg = HwDeviceRegistry::new();

    let p = parse_hw_device_string(&reg, "cuda").unwrap();
    assert_eq!(p.type_, AVHWDeviceType::Cuda);
    assert_eq!(p.name, "cuda0");
    assert_eq!(p.mode, "create");
    assert_eq!(p.device, None);

    let p = parse_hw_device_string(&reg, "vaapi=foo:/dev/dri/renderD128").unwrap();
    assert_eq!(p.type_, AVHWDeviceType::Vaapi);
    assert_eq!(p.name, "foo");
    assert_eq!(p.device.as_deref(), Some("/dev/dri/renderD128"));

    let p = parse_hw_device_string(&reg, "cuda:1").unwrap();
    assert_eq!(p.type_, AVHWDeviceType::Cuda);
    assert_eq!(p.name, "cuda0");
    assert_eq!(p.device.as_deref(), Some("1"));

    // register foo so derive works
    reg.hw_device_init_from_string_parsed("vaapi=foo:/dev/dri/renderD128").unwrap();
    let p = parse_hw_device_string(&reg, "qsv=bar@foo").unwrap();
    assert_eq!(p.type_, AVHWDeviceType::Qsv);
    assert_eq!(p.name, "bar");
    assert_eq!(p.mode, "derive:foo");

    let p = parse_hw_device_string(&reg, "opencl=ocl,platform_idx=0").unwrap();
    assert_eq!(p.type_, AVHWDeviceType::Opencl);
    assert_eq!(p.name, "ocl");
    assert_eq!(p.options.as_deref(), Some("platform_idx=0"));

    let e = parse_hw_device_string(&reg, "bogus").unwrap_err();
    assert_eq!(e, EINVAL);
    let e = parse_hw_device_string(&reg, "cuda=foo").unwrap_err();
    assert_eq!(e, EINVAL); // already exists
}

#[test]
fn hwdevice_invalid_message_format() {
    assert_eq!(
        invalid_device_spec_message("bogus", "unknown device type"),
        "Invalid device specification \"bogus\": unknown device type\n"
    );
    assert_eq!(
        device_creation_failed_message(-38),
        "Device creation failed: -38.\n"
    );
}

#[test]
fn hwdevice_for_filter_picks_last() {
    let mut reg = HwDeviceRegistry::new();
    assert!(reg.hw_device_for_filter().is_none());
    reg.hw_device_init_from_string_parsed("cuda=first").unwrap();
    reg.hw_device_init_from_string_parsed("vaapi=second").unwrap();
    assert_eq!(reg.hw_device_for_filter(), Some("second"));
    reg.filter_hw_device = Some("first".to_owned());
    assert_eq!(reg.hw_device_for_filter(), Some("first"));
}

#[test]
fn resman_get_string_caches_and_uninit() {
    let mut rm = ResourceManager::new(vec![
        FfResourceDefinition {
            resource_id: FfResourceId::GraphCss,
            name: "graph.css",
            data: b"body { color: red; }\0ignored",
            compressed: false,
        },
        FfResourceDefinition {
            resource_id: FfResourceId::GraphHtml,
            name: "graph.html",
            data: b"<html></html>",
            compressed: false,
        },
    ]);
    assert_eq!(rm.get_string(FfResourceId::GraphCss).as_deref(), Some("body { color: red; }"));
    // cached
    assert_eq!(rm.get_string(FfResourceId::GraphCss).as_deref(), Some("body { color: red; }"));
    assert_eq!(rm.get_string(FfResourceId::GraphHtml).as_deref(), Some("<html></html>"));

    rm.uninit();
    // still works (re-reads)
    assert_eq!(rm.get_string(FfResourceId::GraphHtml).as_deref(), Some("<html></html>"));

    // override resource
    rm.set_resource(FfResourceDefinition {
        resource_id: FfResourceId::GraphCss,
        name: "graph.css",
        data: b"new",
        compressed: false,
    });
    assert_eq!(rm.get_string(FfResourceId::GraphCss).as_deref(), Some("new"));

    // compressed resource is unavailable in this port
    let rm2 = ResourceManager::new(vec![FfResourceDefinition {
        resource_id: FfResourceId::GraphCss,
        name: "graph.css",
        data: b"\x1f\x8b...",
        compressed: true,
    }]);
    assert!(rm2.get_string(FfResourceId::GraphCss).is_none());
}
