//! Selects matched listening pairs from a catalog and a saved vote history.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Passage {
    Grandfather,
    Rainbow,
}

impl Passage {
    fn name(self) -> &'static str {
        match self {
            Self::Grandfather => "grandfather",
            Self::Rainbow => "rainbow",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Playlist {
    Mixed,
    Grandfather,
    Rainbow,
}

#[derive(Debug, Deserialize)]
struct Clip {
    id: String,
    voice: String,
    task: Passage,
    script: String,
    sentence: u32,
}

#[derive(Debug, Deserialize)]
struct Vote {
    task: Passage,
    a: Choice,
    b: Choice,
}

#[derive(Debug, Deserialize)]
struct Choice {
    clip: String,
    voice: String,
}

#[derive(Debug, Deserialize)]
struct Request {
    clips: Vec<Clip>,
    votes: Vec<Vote>,
    playlist: Playlist,
    seed: String,
}

#[derive(Debug, Serialize)]
struct Pair<'a> {
    a: &'a str,
    b: &'a str,
}

fn ordered<'a>(a: &'a str, b: &'a str) -> (&'a str, &'a str) {
    if a <= b { (a, b) } else { (b, a) }
}

// Match the existing listener's hash and pair key so saved sessions resume
// at the same unheard pair when the browser switches to the Wasm worker.
fn hash(salt: &str, key: &str) -> u32 {
    salt.chars()
        .chain(key.chars())
        .fold(2_166_136_261, |state, character| {
            (state ^ u32::from(character)).wrapping_mul(16_777_619)
        })
}

fn pair_key(a: &str, b: &str) -> String {
    let (a, b) = ordered(a, b);
    serde_json::json!([a, b]).to_string()
}

fn next_pair(request: &Request, task: Passage) -> Option<Pair<'_>> {
    let salt = format!("{}:{}:{}", request.seed, task.name(), request.votes.len());
    let mut clip_pairs = HashSet::new();
    let mut voice_pairs = HashSet::new();
    let mut exposure = HashMap::new();

    for vote in &request.votes {
        clip_pairs.insert(ordered(&vote.a.clip, &vote.b.clip));
        if vote.task == task {
            voice_pairs.insert(ordered(&vote.a.voice, &vote.b.voice));
            for side in [&vote.a, &vote.b] {
                *exposure.entry(side.voice.as_str()).or_insert(0) += 1;
            }
        }
    }

    let mut groups = Vec::new();
    let mut group_indices = HashMap::new();
    for clip in request.clips.iter().filter(|clip| clip.task == task) {
        let index = *group_indices
            .entry((clip.script.as_str(), clip.sentence))
            .or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
        let count = exposure.get(clip.voice.as_str()).copied().unwrap_or(0);
        groups[index].push((count, hash(&salt, &clip.id), clip));
    }

    let mut best = None;
    for mut group in groups {
        group.sort_unstable_by(|a, b| (a.0, a.1, &a.2.id).cmp(&(b.0, b.1, &b.2.id)));
        for (i, &(count, _, a)) in group.iter().enumerate() {
            for &(other_count, _, b) in &group[i + 1..] {
                let total = count + other_count;
                if best
                    .as_ref()
                    .is_some_and(|((lowest, _, _), _, _)| total > *lowest)
                {
                    break;
                }
                if a.voice == b.voice || clip_pairs.contains(&ordered(&a.id, &b.id)) {
                    continue;
                }
                let repeat = voice_pairs.contains(&ordered(&a.voice, &b.voice));
                let score = (total, repeat, hash(&salt, &pair_key(&a.id, &b.id)));
                if best
                    .as_ref()
                    .is_none_or(|(previous, _, _)| score < *previous)
                {
                    best = Some((score, a, b));
                }
                if !repeat {
                    break;
                }
            }
            if group.get(i + 1).is_some_and(|next| {
                best.as_ref()
                    .is_some_and(|((lowest, _, _), _, _)| count + next.0 > *lowest)
            }) {
                break;
            }
        }
    }

    let (_, a, b) = best?;
    let side = hash(&salt, &format!("side{}", pair_key(&a.id, &b.id))) % 2;
    let (a, b) = if side == 1 { (a, b) } else { (b, a) };
    Some(Pair { a: &a.id, b: &b.id })
}

/// Returns the next pair's clip IDs, or JSON `null` when the playlist is exhausted.
///
/// # Errors
///
/// Returns an error if the request is not valid listener JSON.
pub fn select_pair(input: &str) -> Result<String, serde_json::Error> {
    let request: Request = serde_json::from_str(input)?;
    let pair = match request.playlist {
        Playlist::Grandfather => next_pair(&request, Passage::Grandfather),
        Playlist::Rainbow => next_pair(&request, Passage::Rainbow),
        Playlist::Mixed => {
            let (first, second) = if request
                .votes
                .last()
                .is_some_and(|vote| vote.task == Passage::Grandfather)
            {
                (Passage::Rainbow, Passage::Grandfather)
            } else {
                (Passage::Grandfather, Passage::Rainbow)
            };
            next_pair(&request, first).or_else(|| next_pair(&request, second))
        }
    };
    serde_json::to_string(&pair)
}

/// Selects a listening pair from a browser request.
///
/// # Errors
///
/// Throws a JavaScript error if the request is malformed.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn select_pair_json(input: &str) -> Result<String, JsError> {
    select_pair(input).map_err(|error| JsError::new(&error.to_string()))
}
