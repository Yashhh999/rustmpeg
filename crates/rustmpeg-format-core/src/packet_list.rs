//! `libavformat/packet_list.c` -- the `AVPacket` FIFO used by the demux and
//! mux queues (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `get_packet_defaults()` (the static duplicate of libavcodec/packet.c's
//!   helper; the port reuses
//!   [`rustmpeg_codec_core::packet::get_packet_defaults`])
//! - [`ff_packet_list_put`]
//! - [`ff_packet_list_get`]
//! - [`ff_packet_list_free`]
//!
//! `PacketListEntry`/`PacketList` are an intrusive singly linked list in C
//! (`head`/`tail` pointers). The port uses a [`VecDeque`] of owned packets:
//! `head` is [`PacketList::front`], `tail` is [`PacketList::back`], appending is
//! `push_back`, prepending is `push_front` and `ff_packet_list_get` pops the
//! front. The allocator-failure branches (`AVERROR(ENOMEM)`) are not
//! representable in Rust and are therefore absent; every other branch is
//! kept.

use std::collections::VecDeque;

use rustmpeg_codec_core::packet::{av_packet_alloc, av_packet_make_refcounted, av_packet_move_ref};
use rustmpeg_util::AVPacket;

/// `FF_PACKETLIST_FLAG_PREPEND`: prepend instead of appending.
pub const FF_PACKETLIST_FLAG_PREPEND: i32 = 1 << 0;

/// `PacketList`: a FIFO of `AVPacket`s (`head`/`tail` in C).
#[derive(Debug, Default, Clone)]
pub struct PacketList {
    packets: VecDeque<AVPacket>,
}

impl PacketList {
    /// An empty list (`head = tail = NULL`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `head == NULL`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    /// Number of queued packets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.packets.len()
    }

    /// `head`.
    #[must_use]
    pub fn front(&self) -> Option<&AVPacket> {
        self.packets.front()
    }

    /// `tail`.
    #[must_use]
    pub fn back(&self) -> Option<&AVPacket> {
        self.packets.back()
    }

    /// Iterate from `head` to `tail`.
    pub fn iter(&self) -> impl Iterator<Item = &AVPacket> {
        self.packets.iter()
    }
}

/// `ff_packet_list_put()`: append `pkt` to the list (or prepend it with
/// [`FF_PACKETLIST_FLAG_PREPEND`]).
///
/// With `copy == None` the packet is made reference counted and its reference
/// is *moved* into the list (the source is reset to packet defaults). With a
/// copy callback the callback fills a fresh defaults packet; on failure the
/// packet and the list are unchanged.
pub fn ff_packet_list_put<F>(
    packet_buffer: &mut PacketList,
    pkt: &mut AVPacket,
    copy: Option<F>,
    flags: i32,
) -> i32
where
    F: FnOnce(&mut AVPacket, &AVPacket) -> i32,
{
    let entry = if let Some(copy) = copy {
        // get_packet_defaults(&pktl->pkt); ret = copy(&pktl->pkt, pkt);
        let mut entry = av_packet_alloc();
        let ret = copy(&mut entry, pkt);
        if ret < 0 {
            return ret;
        }
        entry
    } else {
        let ret = av_packet_make_refcounted(pkt);
        if ret < 0 {
            return ret;
        }
        let mut entry = av_packet_alloc();
        av_packet_move_ref(&mut entry, pkt);
        entry
    };

    // pktl->next = NULL;
    // if (packet_buffer->head) { PREPEND -> push front, else tail->next = pktl }
    // else head = pktl;
    // if (update_end_point) tail = pktl;
    if packet_buffer.is_empty() || flags & FF_PACKETLIST_FLAG_PREPEND == 0 {
        packet_buffer.packets.push_back(entry);
    } else {
        packet_buffer.packets.push_front(entry);
    }
    0
}

/// `ff_packet_list_get()`: remove the oldest packet and return it in `pkt`.
///
/// Returns `AVERROR(EAGAIN)` (`-11` on the reference errno table) when the
/// list is empty.
pub fn ff_packet_list_get(pkt_buffer: &mut PacketList, pkt: &mut AVPacket) -> i32 {
    match pkt_buffer.packets.pop_front() {
        None => -crate::errno::EAGAIN,
        Some(entry) => {
            *pkt = entry;
            0
        }
    }
}

/// `ff_packet_list_free()`: wipe the list, releasing every packet.
pub fn ff_packet_list_free(pkt_buf: &mut PacketList) {
    // C walks the list calling av_packet_unref() then av_freep() on each
    // entry; dropping the owned AVPackets releases the same references.
    pkt_buf.packets.clear();
}
