/*
 * Copyright (c) 2025 - softworkz
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! Port of `fftools/resources/resman.c` from FFmpeg release/9.1.
//!
//! The C original exposes embedded graph CSS/HTML resources (optionally
//! gzip-compressed) through a process-global dictionary cache guarded by
//! an `AVMutex`.
//!
//! | C                                      | Rust                                      |
//! |----------------------------------------|-------------------------------------------|
//! | `FFResourceId` / `FFResourceDefinition` | [`FfResourceId`] / [`FfResourceDefinition`] |
//! | `AVDictionary *resource_dic`           | `BTreeMap<String, String>`                |
//! | `AVMutex`                              | `std::sync::Mutex`                        |
//! | `ff_resman_get_string()`               | [`ResourceManager::get_string`] / [`ff_resman_get_string`] |
//! | `ff_resman_uninit()`                   | [`ResourceManager::uninit`] / [`ff_resman_uninit`] |
//!
//! ## Differences / limits
//!
//! * The embedded `ff_graph_html_data` / `ff_graph_css_data` blobs are
//!   compiled into the C fftools build; this clean-room Rust port does not
//!   embed those binary assets.  The registry is therefore injectable via
//!   [`ResourceManager::new`] / [`ResourceManager::set_resource`] so tests
//!   and callers can provide the same bytes.  The default global manager is
//!   empty (returns `None`) unless resources are registered.
//! * Gzip decompression (`CONFIG_RESOURCE_COMPRESSION`) is not implemented
//!   (no zlib dependency here).  `get_string` returns `None` for entries
//!   marked compressed, matching the "unavailable resource" failure path.
//! * `av_log` is not wired; errors are represented as `None`/`Result`.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

/// `FFResourceId` (resman.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum FfResourceId {
    GraphCss = 0,
    GraphHtml = 1,
}

/// `FFResourceDefinition` (resman.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfResourceDefinition {
    pub resource_id: FfResourceId,
    pub name: &'static str,
    pub data: &'static [u8],
    /// Whether `data` is gzip-compressed (`CONFIG_RESOURCE_COMPRESSION`).
    pub compressed: bool,
}

pub const RESOURCE_DEFINITIONS: [FfResourceDefinition; 2] = [
    FfResourceDefinition {
        resource_id: FfResourceId::GraphCss,
        name: "graph.css",
        data: b"",
        compressed: false,
    },
    FfResourceDefinition {
        resource_id: FfResourceId::GraphHtml,
        name: "graph.html",
        data: b"",
        compressed: false,
    },
];

/// Port of `ResourceManagerContext` (resman.c).
#[derive(Debug, Default)]
pub struct ResourceManager {
    resource_dic: Mutex<BTreeMap<String, String>>,
    definitions: Vec<FfResourceDefinition>,
}

impl ResourceManager {
    pub fn new(definitions: Vec<FfResourceDefinition>) -> Self {
        Self {
            resource_dic: Mutex::new(BTreeMap::new()),
            definitions,
        }
    }

    /// Register/override a resource definition.
    pub fn set_resource(&mut self, def: FfResourceDefinition) {
        let rid = def.resource_id;
        if let Some(existing) = self
            .definitions
            .iter_mut()
            .find(|d| d.resource_id == rid)
        {
            *existing = def;
        } else {
            self.definitions.push(def);
        }
        // clear cached value
        if let Ok(mut dic) = self.resource_dic.lock() {
            let name = self
                .definitions
                .iter()
                .find(|d| d.resource_id == rid)
                .map(|d| d.name.to_owned());
            if let Some(name) = name {
                dic.remove(&name);
            }
        }
    }

    /// `ff_resman_uninit()`.
    pub fn uninit(&self) {
        if let Ok(mut dic) = self.resource_dic.lock() {
            dic.clear();
        }
    }

    fn find_definition(&self, resource_id: FfResourceId) -> Option<FfResourceDefinition> {
        self.definitions
            .iter()
            .find(|d| d.resource_id == resource_id)
            .cloned()
    }

    /// `ff_resman_get_string()`.
    ///
    /// Returns the cached/decoded resource string, or `None` when the
    /// resource is missing or cannot be decoded.
    pub fn get_string(&self, resource_id: FfResourceId) -> Option<String> {
        let resource_definition = self.find_definition(resource_id)?;
        // av_assert1(resource_definition.name);
        debug_assert!(!resource_definition.name.is_empty());

        let mut dic = self.resource_dic.lock().ok()?;

        if let Some(v) = dic.get(resource_definition.name) {
            return Some(v.clone());
        }

        let value = if resource_definition.compressed {
            // CONFIG_RESOURCE_COMPRESSION path not available in this port.
            return None;
        } else {
            // C stores the raw bytes as a NUL-terminated string in the dict.
            let bytes = resource_definition.data;
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            String::from_utf8_lossy(&bytes[..end]).into_owned()
        };

        dic.insert(resource_definition.name.to_owned(), value.clone());
        Some(value)
    }
}

static GLOBAL_RESMAN: OnceLock<ResourceManager> = OnceLock::new();

fn global_resman() -> &'static ResourceManager {
    GLOBAL_RESMAN.get_or_init(|| ResourceManager::new(RESOURCE_DEFINITIONS.to_vec()))
}

/// Global `ff_resman_uninit()` equivalent.
pub fn ff_resman_uninit() {
    global_resman().uninit();
}

/// Global `ff_resman_get_string()` equivalent.
pub fn ff_resman_get_string(resource_id: FfResourceId) -> Option<String> {
    global_resman().get_string(resource_id)
}
