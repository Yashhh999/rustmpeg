use rustmpeg_cli::ffmpeg_sched::{Scheduler, sch_dstream, sch_dec_in};
use rustmpeg_cli::graphprint::{GraphPrintGraph, GraphPrintFilter, GraphPrintLink, SectionId, print_filtergraph_text, print_filtergraph_mermaid};
use rustmpeg_cli::sync_queue::{FfSyncQueue, SyncQueueType, SqFrame};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::{averror, AVPacket};

fn pkt(pts: i64, duration: i64) -> SqFrame {
    let mut p = AVPacket::new(&[0u8; 1]);
    p.pts = pts;
    p.dts = pts;
    p.duration = duration;
    p.time_base = AVRational::new(1, 1000);
    p.stream_index = 0;
    SqFrame::Packet(p)
}

fn av_eagain() -> i32 { averror(11) }
fn av_eof() -> i32 { rustmpeg_util::error::AVERROR_EOF }

#[test]
fn oracle_sync_queue_orders_packets_by_receive_constraints() {
    let mut sq = FfSyncQueue::sq_alloc(SyncQueueType::Packets, 1_000_000);
    let s0 = sq.sq_add_stream(true) as usize;
    let s1 = sq.sq_add_stream(true) as usize;
    assert_eq!(sq.sq_send(s0, pkt(0, 100)), 0);
    assert_eq!(sq.sq_send(s1, pkt(0, 100)), 0);
    assert_eq!(sq.sq_send(s0, pkt(100, 100)), 0);
    let mut out = None;
    let r = sq.sq_receive(s0 as i32, &mut out);
    assert_eq!(r, 0, \"first packet should be receivable\");
    let mut out2 = None;
    let r2 = sq.sq_receive(s0 as i32, &mut out2);
    assert_eq!(r2, av_eagain());
}

#[test]
fn oracle_sync_queue_eof_propagation() {
    let mut sq = FfSyncQueue::sq_alloc(SyncQueueType::Packets, 1_000_000);
    let s0 = sq.sq_add_stream(true) as usize;
    assert_eq!(sq.sq_send(s0, pkt(0, 10)), 0);
    assert_eq!(sq.sq_send_eof(s0), 0);
    let mut out = None;
    assert_eq!(sq.sq_receive(s0 as i32, &mut out), 0);
    let mut out2 = None;
    assert_eq!(sq.sq_receive(s0 as i32, &mut out2), av_eof());
}

#[test]
fn oracle_sched_graph_connect_and_send_packet() {
    let mut sch = Scheduler::sch_alloc();
    let demux = sch.sch_add_demux() as usize;
    let ds = sch.sch_add_demux_stream(demux) as usize;
    let dec = sch.sch_add_dec(false) as usize;
    assert_eq!(sch.sch_connect(sch_dstream(demux, ds), sch_dec_in(dec)), 0);

    let mut p = AVPacket::new(&[1,2,3]);
    p.stream_index = ds as i32;
    p.pts = 0;
    p.time_base = AVRational::new(1, 1000);
    let r = sch.sch_demux_send(demux, &mut p, 0);
    assert_eq!(r, 0);

    let mut got = AVPacket::default();
    let rr = sch.sch_dec_receive(dec, &mut got);
    assert_eq!(rr, 0);
    assert_eq!(got.pts, 0);
}

#[test]
fn oracle_graphprint_sections_and_output() {
    assert_eq!(SectionId::Root.name(), \"root\");
    assert_eq!(SectionId::Filters.name(), \"filters\");
    let g = GraphPrintGraph {
        name: \"g\".into(),
        filters: vec![GraphPrintFilter{name:\"in\".into(),filter:\"buffer\".into()}, GraphPrintFilter{name:\"out\".into(),filter:\"buffersink\".into()}],
        links: vec![GraphPrintLink{src_filter:0,src_pad:0,dst_filter:1,dst_pad:0,media_type:\"video\".into()}],
    };
    let t = print_filtergraph_text(&g);
    assert!(t.contains(\"graph g (2 filters, 1 links)\"));
    assert!(t.contains(\"link[0] 0.0 -> 1.0 type=video\"));
    let m = print_filtergraph_mermaid(&g);
    assert!(m.contains(\"flowchart LR\"));
    assert!(m.contains(\"n0 --> n1\"));
}
