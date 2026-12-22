use std::fs;
use std::path::Path;

use rand::seq::SliceRandom;

pub const PROMPTS_FILENAME: &str = "prompts.txt";

#[cfg(windows)]
const LINE_ENDING: &str = "\r\n";
#[cfg(not(windows))]
const LINE_ENDING: &str = "\n";

pub const ADJECTIVES: &[&str] = &[
    "ancient",
    "amber",
    "armored",
    "bioluminescent",
    "brass",
    "ceramic",
    "clockwork",
    "cobalt",
    "cosmic",
    "cozy",
    "crimson",
    "crystalline",
    "cybernetic",
    "dusty",
    "electric",
    "emerald",
    "enchanted",
    "feathered",
    "fiery",
    "floating",
    "fluffy",
    "frosted",
    "giant",
    "gilded",
    "glass",
    "glowing",
    "golden",
    "grumpy",
    "holographic",
    "icy",
    "iridescent",
    "jade",
    "knitted",
    "luminous",
    "marble",
    "mechanical",
    "miniature",
    "misty",
    "moonlit",
    "mossy",
    "neon",
    "obsidian",
    "origami",
    "ornate",
    "overgrown",
    "painted",
    "paper",
    "pastel",
    "plush",
    "porcelain",
    "prismatic",
    "radiant",
    "rainbow",
    "retro",
    "royal",
    "rusty",
    "scarlet",
    "shimmering",
    "silver",
    "sleepy",
    "snowy",
    "solar",
    "sparkling",
    "spotted",
    "starlit",
    "steampunk",
    "stone",
    "stormy",
    "striped",
    "sunlit",
    "tiny",
    "translucent",
    "tropical",
    "turquoise",
    "velvet",
    "vintage",
    "volcanic",
    "weathered",
    "whimsical",
    "winged",
    "wooden",
];

pub const NOUNS: &[&str] = &[
    "airship",
    "alchemist",
    "alpaca",
    "astronaut",
    "badger",
    "bear",
    "beetle",
    "bicycle",
    "bonsai tree",
    "butterfly",
    "cactus",
    "capybara",
    "castle",
    "cat",
    "chameleon",
    "cottage",
    "crane",
    "crow",
    "deer",
    "detective",
    "diver",
    "dragon",
    "elephant",
    "explorer",
    "falcon",
    "firefly",
    "flamingo",
    "fox",
    "frog",
    "galleon",
    "giraffe",
    "golem",
    "hedgehog",
    "hot air balloon",
    "hummingbird",
    "jellyfish",
    "knight",
    "koala",
    "koi fish",
    "kraken",
    "lantern",
    "lighthouse",
    "lion",
    "lizard",
    "llama",
    "locomotive",
    "moth",
    "mushroom house",
    "narwhal",
    "observatory",
    "octopus",
    "otter",
    "owl",
    "panda",
    "parrot",
    "peacock",
    "pelican",
    "penguin",
    "phoenix",
    "pirate",
    "puffin",
    "rabbit",
    "raccoon",
    "red panda",
    "robot",
    "samurai",
    "scarecrow",
    "seahorse",
    "sloth",
    "snail",
    "spaceship",
    "squirrel",
    "submarine",
    "swan",
    "teapot",
    "tiger",
    "toucan",
    "turtle",
    "unicorn",
    "violin",
    "whale",
    "windmill",
    "wizard",
    "wolf",
];

pub const VERBS: &[&str] = &[
    "baking bread in a cozy kitchen",
    "balancing on a tightrope",
    "brewing tea in a forest",
    "building a sandcastle",
    "camping under aurora skies",
    "climbing a mossy tower",
    "conducting a tiny orchestra",
    "cooking ramen at a night stall",
    "crossing a rope bridge",
    "dancing in the rain",
    "delivering letters at dawn",
    "diving through coral reefs",
    "drifting down a canyon river",
    "exploring a sunken ruin",
    "fishing off a wooden pier",
    "floating in outer space",
    "flying over snowy peaks",
    "forging a glowing sword",
    "gardening on a sunlit rooftop",
    "gliding through lanterns",
    "guiding a paper boat",
    "hiking across a desert ridge",
    "juggling glowing orbs",
    "launching a kite on a cliff",
    "mending a tattered sail",
    "navigating a foggy harbor",
    "painting a sunlit canvas",
    "perched on a crescent moon",
    "playing a violin in autumn",
    "playing chess in a park",
    "reading under a streetlamp",
    "repairing a vintage clock",
    "resting inside a greenhouse",
    "riding a bicycle along the coast",
    "rowing across a misty lake",
    "running through autumn leaves",
    "sailing through starry clouds",
    "searching a sunlit library",
    "sipping coffee at a cafe",
    "skateboarding down a neon street",
    "skiing down a glacier",
    "sleeping on a stack of books",
    "soaring above a canyon",
    "standing beside a waterfall",
    "stargazing from a mountain peak",
    "strolling through a flower market",
    "surfing a giant wave",
    "swimming past sunken arches",
    "tending glowing mushrooms",
    "wandering a bamboo grove",
    "watching a stormy sunset",
    "weaving a tapestry of stars",
    "working on a glowing laptop",
];

pub const ART_STYLES: &[&str] = &[
    "art deco poster",
    "art nouveau illustration",
    "botanical illustration",
    "cel shaded anime",
    "charcoal and ink sketch",
    "cinematic film still",
    "claymation miniature",
    "comic book illustration",
    "cyberpunk photo",
    "diorama photography",
    "fantasy concept art",
    "gouache painting",
    "impressionist oil painting",
    "ink wash painting",
    "isometric 3D render",
    "low poly 3D art",
    "macro photography",
    "mosaic tile art",
    "neon noir photography",
    "oil painting",
    "papercraft diorama",
    "pastel chalk drawing",
    "pixel art",
    "retro 80s sci-fi art",
    "retro synthwave",
    "stained glass window",
    "storybook illustration",
    "studio ghibli style",
    "ukiyo-e woodblock print",
    "vintage travel poster",
    "watercolor painting",
    "woodcut engraving",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptLists {
    pub adjectives: Vec<String>,
    pub nouns: Vec<String>,
    pub verbs: Vec<String>,
    pub art_styles: Vec<String>,
}

impl PromptLists {
    pub fn defaults() -> Self {
        Self {
            adjectives: ADJECTIVES.iter().map(|s| (*s).to_string()).collect(),
            nouns: NOUNS.iter().map(|s| (*s).to_string()).collect(),
            verbs: VERBS.iter().map(|s| (*s).to_string()).collect(),
            art_styles: ART_STYLES.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    pub fn random_prompt(&self) -> String {
        let mut rng = rand::thread_rng();
        let adj = self
            .adjectives
            .choose(&mut rng)
            .map(String::as_str)
            .unwrap_or("glowing");
        let noun = self
            .nouns
            .choose(&mut rng)
            .map(String::as_str)
            .unwrap_or("fox");
        let verb = self
            .verbs
            .choose(&mut rng)
            .map(String::as_str)
            .unwrap_or("floating in space");
        let style = self
            .art_styles
            .choose(&mut rng)
            .map(String::as_str)
            .unwrap_or("watercolor painting");
        format!("{adj} {noun} {verb}, {style}")
    }
}

pub fn format_default_prompts_file() -> String {
    let eol = LINE_ENDING;
    let mut out = String::new();
    out.push_str("# Mystery Mode word lists for AI Sliding Puzzle (genSlide)");
    out.push_str(eol);
    out.push_str("# Format: \"<adjective> <noun> <verb>, <art_style>\"");
    out.push_str(eol);
    out.push_str("#");
    out.push_str(eol);
    out.push_str("# - Put one entry per line under each [section].");
    out.push_str(eol);
    out.push_str("# - Blank lines and lines starting with '#' are ignored.");
    out.push_str(eol);
    out.push_str("# - Changes are picked up automatically on the next Reroll or puzzle (no restart needed).");
    out.push_str(eol);
    out.push_str("# - If a section is left empty, the built-in default list is used as a fallback.");
    out.push_str(eol);
    out.push_str("# - Delete this file and relaunch the app to regenerate the defaults.");
    out.push_str(eol);

    for (header, list) in [
        ("[adjectives]", ADJECTIVES),
        ("[nouns]", NOUNS),
        ("[verbs]", VERBS),
        ("[art_styles]", ART_STYLES),
    ] {
        out.push_str(eol);
        out.push_str(header);
        out.push_str(eol);
        for item in list {
            out.push_str(item);
            out.push_str(eol);
        }
    }
    out
}

/// Auto-create `prompts.txt` with the default word lists if it does not exist yet.
pub fn ensure_prompts_file(path: &Path) {
    if path.exists() {
        return;
    }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(path, format_default_prompts_file());
}

#[derive(Clone, Copy)]
enum Section {
    Adjectives,
    Nouns,
    Verbs,
    ArtStyles,
}

/// Parse a `prompts.txt` file, falling back to built-in defaults for any omitted or empty section.
pub fn parse_prompts_text(text: &str) -> PromptLists {
    let mut adjectives = Vec::new();
    let mut nouns = Vec::new();
    let mut verbs = Vec::new();
    let mut art_styles = Vec::new();
    let mut current: Option<Section> = None;

    // Strip optional UTF-8 BOM (Windows Notepad often writes one).
    let clean_text = text.strip_prefix('\u{feff}').unwrap_or(text);

    for raw_line in clean_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim().to_ascii_lowercase();
            current = match header.as_str() {
                "adjectives" | "adjective" => Some(Section::Adjectives),
                "nouns" | "noun" => Some(Section::Nouns),
                "verbs" | "verb" => Some(Section::Verbs),
                "art_styles" | "art styles" | "artstyles" | "art_style" | "artstyle" | "styles"
                | "style" => Some(Section::ArtStyles),
                _ => None,
            };
            continue;
        }
        match current {
            Some(Section::Adjectives) => adjectives.push(line.to_string()),
            Some(Section::Nouns) => nouns.push(line.to_string()),
            Some(Section::Verbs) => verbs.push(line.to_string()),
            Some(Section::ArtStyles) => art_styles.push(line.to_string()),
            None => {}
        }
    }

    let defaults = PromptLists::defaults();
    PromptLists {
        adjectives: if adjectives.is_empty() {
            defaults.adjectives
        } else {
            adjectives
        },
        nouns: if nouns.is_empty() {
            defaults.nouns
        } else {
            nouns
        },
        verbs: if verbs.is_empty() {
            defaults.verbs
        } else {
            verbs
        },
        art_styles: if art_styles.is_empty() {
            defaults.art_styles
        } else {
            art_styles
        },
    }
}

pub fn load_prompts_from_path(path: &Path) -> PromptLists {
    match fs::read_to_string(path) {
        Ok(content) => parse_prompts_text(&content),
        Err(_) => PromptLists::defaults(),
    }
}

/// Generate a random visual prompt by live-reloading `prompts.txt` (falling back to built-in lists).
pub fn random_prompt_from_path(path: &Path) -> String {
    load_prompts_from_path(path).random_prompt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn word_lists_are_non_empty_and_unique() {
        for (name, list) in [
            ("ADJECTIVES", ADJECTIVES),
            ("NOUNS", NOUNS),
            ("VERBS", VERBS),
            ("ART_STYLES", ART_STYLES),
        ] {
            assert!(!list.is_empty(), "{name} should not be empty");
            let mut seen = HashSet::new();
            for item in list {
                assert!(!item.trim().is_empty(), "{name} contains blank entry");
                assert!(seen.insert(*item), "duplicate entry '{item}' in {name}");
            }
        }
    }

    #[test]
    fn random_prompt_matches_expected_format() {
        let prompt = PromptLists::defaults().random_prompt();
        assert!(prompt.contains(", "), "prompt should include ', <artstyle>': {prompt}");
        assert!(prompt.len() > 12);
    }

    #[test]
    fn default_file_roundtrips_cleanly() {
        let formatted = format_default_prompts_file();
        let parsed = parse_prompts_text(&formatted);
        assert_eq!(parsed, PromptLists::defaults());
    }

    #[test]
    fn parse_handles_bom_comments_and_fallback() {
        let sample = "\u{feff}# User edited list\r\n\r\n[NOUNS]\r\ncapybara\r\n; ignore comment\r\n[Art Styles]\r\nclaymation\r\n";
        let parsed = parse_prompts_text(sample);
        assert_eq!(parsed.nouns, vec!["capybara".to_string()]);
        assert_eq!(parsed.art_styles, vec!["claymation".to_string()]);
        // Unspecified sections fall back to built-in defaults
        assert_eq!(parsed.adjectives.len(), ADJECTIVES.len());
        assert_eq!(parsed.verbs.len(), VERBS.len());
    }

    #[test]
    fn ensure_and_live_reload_from_disk() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "genslide_prompts_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let path = tmp_dir.join(PROMPTS_FILENAME);

        ensure_prompts_file(&path);
        assert!(path.exists(), "prompts.txt should be auto-created");
        assert_eq!(load_prompts_from_path(&path), PromptLists::defaults());

        // Overwrite with custom 1-item lists and verify live reload picks it up immediately.
        fs::write(
            &path,
            "[adjectives]\nsparkling\n[nouns]\ncapybara\n[verbs]\neating ramen\n[art_styles]\nclaymation\n",
        )
        .unwrap();
        assert_eq!(
            random_prompt_from_path(&path),
            "sparkling capybara eating ramen, claymation"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
