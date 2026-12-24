//! `libavformat/ip.c` + `libavformat/ip.h` -- IP source filter helpers
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `IPSourceFilters` (`ip.h`) as [`IPSourceFilters`]
//! - the static helper `compare_addr()` as the private [`compare_addr`]
//! - [`ff_ip_check_source_lists`]
//! - [`ff_ip_resolve_host`]
//! - the static helpers `ip_parse_addr_list()` and
//!   `ip_parse_sources_and_blocks()`
//! - [`ff_ip_parse_sources`], [`ff_ip_parse_blocks`], [`ff_ip_reset_filters`]
//!
//! # Rust model
//!
//! * `struct sockaddr_storage` / `sockaddr_storage *` is
//!   [`std::net::SocketAddr`] / `Vec<SocketAddr>`. The two C fields
//!   `*_addrs` plus their `int nb_*_addrs` counters are kept as a `Vec` and an
//!   `i32` field with the exact C names and order; the parse helpers keep the
//!   vector and counter in sync (`av_dynarray2_add` appends one entry and bumps
//!   the counter).
//! * `void *log_ctx` and `av_log()` are omitted (no log context is threaded
//!   through this crate); the messages
//!   `"getaddrinfo(%s, %s): %s\n"` and
//!   `"Simultaneously including and excluding sources is not supported.\n"`
//!   have no effect on return values.
//! * `struct addrinfo *` is `Option<Vec<SocketAddr>>`; `None` is the C `NULL`
//!   returned on `getaddrinfo()` failure. Only the first entry is consumed by
//!   `ip_parse_addr_list()`, exactly like C's `ai->ai_addr`.
//! * `av_get_token()` is [`rustmpeg_util::opt::av_get_token`].
//!
//! # Documented skips
//!
//! * Allocation failures (`AVERROR(ENOMEM)` from `av_get_token` and
//!   `av_dynarray2_add`) cannot occur in the Rust model.
//! * Network/protocol servers are out of scope for this port; `ip.c` is the
//!   pure-CPU source-filter helper used by the UDP/RTP protocols.
//! * `std::net::ToSocketAddrs` does not expose the C `hints` fields
//!   (`ai_socktype = SOCK_DGRAM`, `ai_family = AF_UNSPEC`, `ai_flags = 0` in
//!   the only caller); the parameters are kept for API fidelity but the
//!   standard resolver uses its own fixed hints. Numeric addresses, the
//!   empty/`?` NULL-node case and ordinary host names resolve identically on
//!   the supported platforms.
//!
//! # Traps
//!
//! * `compare_addr()` ignores ports: for `AF_INET` it compares only
//!   `sin_addr.s_addr` and for `AF_INET6` only the 16-byte `s6_addr`.
//!   Different address families never compare equal (`1`).
//! * Excludes win: if `nb_exclude_addrs` is non-zero, a matching exclude
//!   address returns `1` before the include list is examined.
//! * A non-empty include list with no match returns `1` (drop); an empty
//!   include list with no exclude match returns `0` (process).
//! * Passing both include and exclude lists makes
//!   [`ff_ip_parse_sources`] / [`ff_ip_parse_blocks`] return
//!   `AVERROR(EINVAL)`, but the addresses already parsed stay in the filter.
//! * The parse helpers append to existing lists; they do not reset them.
//!   [`ff_ip_reset_filters`] clears both lists and both counters.
//! * An empty token (e.g. `"1.2.3.4,,5.6.7.8"`) is passed to
//!   `ff_ip_resolve_host` as `""`, which sets C's `node = NULL`; the resolver
//!   then models `getaddrinfo(NULL, ...)` with the loopback host.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate
)]

use std::net::{SocketAddr, ToSocketAddrs};

use rustmpeg_util::error::averror;
use rustmpeg_util::opt::av_get_token;

use crate::errno::EINVAL;

/// `IPSourceFilters` (`libavformat/ip.h`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IPSourceFilters {
    /// `int nb_include_addrs`.
    pub nb_include_addrs: i32,
    /// `int nb_exclude_addrs`.
    pub nb_exclude_addrs: i32,
    /// `struct sockaddr_storage *include_addrs`.
    pub include_addrs: Vec<SocketAddr>,
    /// `struct sockaddr_storage *exclude_addrs`.
    pub exclude_addrs: Vec<SocketAddr>,
}

/// `compare_addr()`: returns `0` when the two socket addresses have the same
/// family and address bytes, non-zero otherwise.
///
/// Ports are deliberately ignored (C compares `sin_addr.s_addr` and
/// `s6_addr` only).
fn compare_addr(a: &SocketAddr, b: &SocketAddr) -> i32 {
    match (a, b) {
        (SocketAddr::V4(a), SocketAddr::V4(b)) => {
            // ((const struct sockaddr_in *)a)->sin_addr.s_addr !=
            // ((const struct sockaddr_in *)b)->sin_addr.s_addr
            i32::from(a.ip().octets() != b.ip().octets())
        }
        (SocketAddr::V6(a), SocketAddr::V6(b)) => {
            // memcmp(s6_addr_a, s6_addr_b, 16)
            let x = a.ip().octets();
            let y = b.ip().octets();
            let mut ret = 0i32;
            for i in 0..16 {
                if x[i] != y[i] {
                    ret = if x[i] < y[i] { -1 } else { 1 };
                    break;
                }
            }
            ret
        }
        // a->ss_family != b->ss_family (including unknown families,
        // where the C code falls through to `return 1`)
        _ => 1,
    }
}

/// `ff_ip_check_source_lists()`: checks the source address against the IP
/// source filters.
///
/// Returns `0` if the packet should be processed based on the filter, `1` if
/// the packet can be dropped.
pub fn ff_ip_check_source_lists(
    source_addr_ptr: &SocketAddr,
    s: &IPSourceFilters,
) -> i32 {
    // If nb_exclude_addrs is non-zero, loop over the exclude list; a match
    // returns 1 immediately. Negative counts iterate zero times, like C.
    let mut i = 0i32;
    if s.nb_exclude_addrs != 0 {
        while i < s.nb_exclude_addrs {
            if let Some(addr) = s.exclude_addrs.get(i as usize) {
                if compare_addr(source_addr_ptr, addr) == 0 {
                    return 1;
                }
            }
            i += 1;
        }
    }

    if s.nb_include_addrs != 0 {
        i = 0;
        while i < s.nb_include_addrs {
            if let Some(addr) = s.include_addrs.get(i as usize) {
                if compare_addr(source_addr_ptr, addr) == 0 {
                    return 0;
                }
            }
            i += 1;
        }
        return 1;
    }

    0
}

/// `ff_ip_resolve_host()`: resolves `hostname` into a list of socket
/// addresses (`struct addrinfo *`).
///
/// `None` models the C `NULL` returned when `getaddrinfo()` fails.
///
/// The C `log_ctx` argument and its error log are omitted. `type`, `family`
/// and `flags` are kept in the signature but the standard Rust resolver does
/// not accept `addrinfo` hints (see the module docs).
#[must_use]
pub fn ff_ip_resolve_host(
    hostname: Option<&str>,
    port: i32,
    _type: i32,
    _family: i32,
    _flags: i32,
) -> Option<Vec<SocketAddr>> {
    // service: "0" unless port > 0, in which case the decimal port.
    let service_port: u16 = if port > 0 {
        match u16::try_from(port) {
            Ok(p) => p,
            Err(_) => return None,
        }
    } else {
        0
    };

    // const char *node = 0;
    // if ((hostname) && (hostname[0] != '\0') && (hostname[0] != '?'))
    //     node = hostname;
    let node: Option<&str> = match hostname {
        Some(h) if !h.is_empty() && !h.starts_with('?') => Some(h),
        _ => None,
    };

    let result = match node {
        Some(host) => (host, service_port).to_socket_addrs(),
        // getaddrinfo(NULL, service, { .ai_socktype = SOCK_DGRAM,
        // .ai_family = AF_UNSPEC }) returns the loopback addresses. The
        // standard resolver spells the loopback host as "localhost".
        None => ("localhost", service_port).to_socket_addrs(),
    };

    match result {
        Ok(addrs) => {
            let list: Vec<SocketAddr> = addrs.collect();
            if list.is_empty() {
                // getaddrinfo() success always yields at least one addrinfo.
                None
            } else {
                Some(list)
            }
        }
        Err(_) => {
            // av_log(log_ctx, AV_LOG_ERROR, "getaddrinfo(%s, %s): %s\n",
            //        node ? node : "unknown", service, gai_strerror(error));
            None
        }
    }
}

/// `ip_parse_addr_list()`: parse `buf` as a comma-separated address list and
/// append the resolved addresses to `address_list`.
fn ip_parse_addr_list(
    buf: &str,
    address_list: &mut Vec<SocketAddr>,
    address_list_size: &mut i32,
) -> i32 {
    // The C loop treats buf as a NUL-terminated C string; stop at the first
    // embedded NUL just like C.
    let buf = match buf.find('\0') {
        Some(pos) => &buf[..pos],
        None => buf,
    };
    let bytes = buf.as_bytes();
    let mut pos = 0usize;

    // while (buf && buf[0]) { ... }
    while pos < bytes.len() && bytes[pos] != 0 {
        // char *host = av_get_token(&buf, ",");
        let host = av_get_token(buf, &mut pos, ",");

        // ai = ff_ip_resolve_host(log_ctx, host, 0, SOCK_DGRAM, AF_UNSPEC, 0);
        let ai = ff_ip_resolve_host(Some(&host), 0, 2, 0, 0);

        if let Some(addrs) = ai {
            // struct sockaddr_storage source_addr = {0};
            // memcpy(&source_addr, ai->ai_addr, ai->ai_addrlen);
            // freeaddrinfo(ai);
            if let Some(&source_addr) = addrs.first() {
                // av_dynarray2_add(...) appends one sockaddr_storage and
                // increments *address_list_size_ptr.
                address_list.push(source_addr);
                *address_list_size += 1;
            }
        } else {
            return averror(EINVAL);
        }

        // if (*buf) buf++;
        if pos < bytes.len() && bytes[pos] != 0 {
            pos += 1;
        }
    }

    0
}

/// `ip_parse_sources_and_blocks()`.
fn ip_parse_sources_and_blocks(
    buf: &str,
    filters: &mut IPSourceFilters,
    parse_include_list: bool,
) -> i32 {
    let ret = if parse_include_list {
        ip_parse_addr_list(
            buf,
            &mut filters.include_addrs,
            &mut filters.nb_include_addrs,
        )
    } else {
        ip_parse_addr_list(
            buf,
            &mut filters.exclude_addrs,
            &mut filters.nb_exclude_addrs,
        )
    };

    if ret >= 0 && filters.nb_include_addrs != 0 && filters.nb_exclude_addrs != 0 {
        // av_log(log_ctx, AV_LOG_ERROR,
        //        "Simultaneously including and excluding sources is not supported.\n");
        return averror(EINVAL);
    }
    ret
}

/// `ff_ip_parse_sources()`: parse the `address[,address]` source list in
/// `buf` and add it to the include list of `filters`.
///
/// Returns `0` on success, a negative `AVERROR` on error.
pub fn ff_ip_parse_sources(buf: &str, filters: &mut IPSourceFilters) -> i32 {
    ip_parse_sources_and_blocks(buf, filters, true)
}

/// `ff_ip_parse_blocks()`: parse the `address[,address]` source block list
/// in `buf` and add it to the exclude list of `filters`.
///
/// Returns `0` on success, a negative `AVERROR` on error.
pub fn ff_ip_parse_blocks(buf: &str, filters: &mut IPSourceFilters) -> i32 {
    ip_parse_sources_and_blocks(buf, filters, false)
}

/// `ff_ip_reset_filters()`: clear both filter lists and their counters.
pub fn ff_ip_reset_filters(filters: &mut IPSourceFilters) {
    // av_freep(&filters->exclude_addrs);
    filters.exclude_addrs.clear();
    // av_freep(&filters->include_addrs);
    filters.include_addrs.clear();
    filters.nb_include_addrs = 0;
    filters.nb_exclude_addrs = 0;
}
