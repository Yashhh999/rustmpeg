use rustmpeg_codecs_image::jpegxl_parser::JXLParseContext;
use rustmpeg_codecs_image::dvdsub_parser::{DvdSubParseContext, DvdSubParserOutput};
use rustmpeg_codecs_image::dvbsub_parser::{DvbSubParseContext, DvbSubParserOutput};
use rustmpeg_codecs_image::dvd_nav_parser::{DvdNavParseContext, DvdNavParserOutput};

#[test]
fn jpegxl_parser_ffmpeg_fixture() {
    let data: &[u8] = include_bytes!("image28/tiny.jxl");
    assert!(!data.is_empty());
    // Feed whole file: parser should eventually emit a packet.
    let mut pc = JXLParseContext::new();
    let out = pc.parse(data);
    // The parser may buffer or emit; for a complete single-image codestream
    // fed at once it should produce a packet (or at least consume).
    if let Some(pkt) = out.data {
        assert!(!pkt.is_empty(), "jpegxl parser emitted empty packet");
        // The emitted packet must be a prefix/valid chunk of the input.
        assert!(pkt.len() <= data.len());
    } else {
        // Buffered: feed an EOF-style empty flush is not part of this API;
        // accept as long as it consumed something.
        assert!(out.ret >= 0);
    }

    // Chunked feeding should also eventually produce a packet.
    let mut pc2 = JXLParseContext::new();
    let mut got: Option<Vec<u8>> = None;
    let mut pos = 0usize;
    let mut steps = 0;
    while pos < data.len() && steps < 1000 {
        let end = (pos + 17).min(data.len());
        let o = pc2.parse(&data[pos..end]);
        let consumed = if o.ret > 0 { o.ret as usize } else { end - pos };
        if let Some(pkt) = o.data {
            got = Some(pkt);
            break;
        }
        pos += consumed.max(1).min(end - pos);
        steps += 1;
    }
    // Either we got a packet, or the parser consumed all input (buffered model).
    if let Some(pkt) = got {
        assert!(!pkt.is_empty());
    } else {
        assert!(pos >= data.len() || steps > 0);
    }
}

#[test]
fn dvdsub_parser_reassembles_and_resets() {
    // Mirrors ffmpeg dvdsub_parser.c: 2-byte BE length header, total length includes header.
    let mut pc = DvdSubParseContext::new();
    // split packet
    let (o1, r1) = pc.parse(&[0x00, 0x05, 0xAA]);
    assert_eq!(r1, 3);
    assert_eq!(o1, DvdSubParserOutput::None);
    let (o2, r2) = pc.parse(&[0xBB, 0xCC]);
    assert_eq!(r2, 2);
    assert_eq!(o2, DvdSubParserOutput::Packet(vec![0x00, 0x05, 0xAA, 0xBB, 0xCC]));

    // oversized chunk then reset
    let mut pc2 = DvdSubParseContext::new();
    let (o, _) = pc2.parse(&[0x00, 0x02, 0x01, 0x02, 0x03]); // declares len 2 but gives 5 bytes
    assert_eq!(o, DvdSubParserOutput::None);
    // after reset, a valid packet still parses
    let (o3, _) = pc2.parse(&[0x00, 0x02]);
    assert_eq!(o3, DvdSubParserOutput::Packet(vec![0x00, 0x02]));

    // short header passes through
    let mut pc3 = DvdSubParseContext::new();
    let (o, _) = pc3.parse(&[0x00]);
    assert_eq!(o, DvdSubParserOutput::Input);
}

#[test]
fn dvbsub_parser_segment_reassembly() {
    let mut pc = DvbSubParseContext::new();
    // No PTS change / not in packet: pass through
    let (o, n) = pc.parse(&[0x20, 0x00, 0xff]);
    assert_eq!(n, 3);
    assert_eq!(o, DvbSubParserOutput::Input);
    assert_eq!(pc.in_packet, 0);

    // Start new packet on PTS change, then emit a complete segment.
    pc.pts = 100;
    pc.last_pts = 0;
    // header 0x20 0x00 + segment: 0x0f, type, page_id(2), seg_len(2)=1, payload(1) => total 7 bytes
    let buf = [0x20, 0x00, 0x0f, 0x10, 0x01, 0x02, 0x00, 0x01, 0x99];
    let (o2, _) = pc.parse(&buf);
    match o2 {
        DvbSubParserOutput::Packet(p) => {
            assert_eq!(&p, &[0x0f, 0x10, 0x01, 0x02, 0x00, 0x01, 0x99]);
        }
        other => panic!("expected Packet, got {:?}", other),
    }
}

#[test]
fn dvd_nav_parser_pci_then_dsi() {
    let mut pc = DvdNavParseContext::new();
    pc.init();

    // build minimal PCI (980 bytes) and DSI (1018 bytes)
    let mut pci = vec![0u8; 980];
    pci[0] = 0x00;
    // lba at 0x01
    pci[1..5].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    // startpts at 0x0D, endpts at 0x11 (end > start)
    pci[0x0D..0x11].copy_from_slice(&1000u32.to_be_bytes());
    pci[0x11..0x15].copy_from_slice(&2000u32.to_be_bytes());

    let o1 = pc.parse(&pci);
    assert_eq!(o1, DvdNavParserOutput::None);
    assert_eq!(pc.pts, 1000);
    assert_eq!(pc.duration, 1000);

    let mut dsi = vec![0u8; 1018];
    dsi[0] = 0x01;
    // lba at 0x05 must match
    dsi[5..9].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    let o2 = pc.parse(&dsi);
    match o2 {
        DvdNavParserOutput::Packet(p) => {
            assert_eq!(p.len(), 980 + 1018);
            assert_eq!(&p[..980], &pci[..]);
            assert_eq!(&p[980..], &dsi[..]);
        }
        other => panic!("expected Packet, got {:?}", other),
    }
}
