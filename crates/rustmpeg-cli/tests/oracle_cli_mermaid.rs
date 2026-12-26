use std::path::PathBuf;
use std::process::Command;

fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(format!("{name}.exe"));
        if !cand.is_file() {
            continue;
        }
        let out = Command::new(&cand).arg("-version").output().ok();
        let Some(out) = out else { continue; };
        let mut txt = String::from_utf8_lossy(&out.stdout).to_string();
        txt.push_str(&String::from_utf8_lossy(&out.stderr));
        if txt.to_lowercase().contains("rustmpeg") {
            continue;
        }
        // ensure it's ffmpeg 9.1
        if txt.contains("ffprobe version 9.1") || txt.contains("ffmpeg version 9.1") {
            return Some(cand);
        }
    }
    None
}

#[test]
fn oracle_ffprobe_recognizes_mermaid_but_rejects_non_graph_use() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe 9.1 not found on PATH");
        return;
    };
    let out = Command::new(&ffprobe)
        .args(["-of", "mermaid", "-i", "NUL"])
        .output()
        .expect("run ffprobe");
    let mut txt = String::from_utf8_lossy(&out.stdout).to_string();
    txt.push_str(&String::from_utf8_lossy(&out.stderr));
    assert!(
        txt.contains("Output format 'mermaid' can only draw filter graphs"),
        "expected mermaid-recognized diagram-only error, got: {txt}"
    );
    assert!(
        !txt.contains("Unknown output format"),
        "mermaid must be recognized by ffprobe 9.1: {txt}"
    );
}

#[test]
fn oracle_ffmpeg_print_graphs_mermaid_structure_matches_port_constants() {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("skip: ffmpeg 9.1 not found on PATH");
        return;
    };
    let tmp = std::env::temp_dir().join("rustmpeg_oracle_mermaid.txt");
    let _ = std::fs::remove_file(&tmp);
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=16x16:d=0.1",
            "-vf", "null",
            "-print_graphs",
            "-print_graphs_file", tmp.to_str().unwrap(),
            "-print_graphs_format", "mermaid",
            "-frames:v", "1",
            "-f", "null", "-",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg -print_graphs mermaid failed");
    let got = std::fs::read_to_string(&tmp).expect("read mermaid output");
    let _ = std::fs::remove_file(&tmp);

    // Byte/structure oracle against ffmpeg 9.1 mermaid graph output.
    assert!(got.starts_with("%%{init: {\"theme\": \"base\""), "missing mermaid init directive");
    assert!(got.contains("\"curve\": \"monotoneX\""));
    assert!(got.contains("\"rankSpacing\": 10,"));
    assert!(got.contains("\"nodeSpacing\": 10,"));
    assert!(got.contains("\"fontFamily\": \"Roboto,Segoe UI,sans-serif\""));
    assert!(got.contains("flowchart LR\n"));
    assert!(got.contains("gradient_def@{ shape: text, label: \"<svg"));
    assert!(got.contains("ff-filtergradient"));
    assert!(got.contains("ff-radgradient"));
    assert!(got.contains("subgraph Graph_"));
    assert!(got.contains("class Graph_"));
    assert!(got.contains("ff-filters"));

    // Our ported constants must match the oracle's structural tokens.
    assert_eq!(&rustmpeg_cli::tf_mermaid::INIT_DIRECTIVE[..9], "%%{init: ");
    assert!(rustmpeg_cli::tf_mermaid::INIT_DIRECTIVE.contains("\"curve\": \"monotoneX\""));
    assert!(rustmpeg_cli::tf_mermaid::INIT_DIRECTIVE.contains("\"rankSpacing\": 10,"));
    assert!(rustmpeg_cli::tf_mermaid::INIT_DIRECTIVE_ER.contains("\"layout\": \"elk\""));
    assert!(rustmpeg_cli::tf_mermaid::INIT_DIRECTIVE_ER.contains("\"er\": {"));
    assert!(rustmpeg_cli::tf_mermaid::AVTEXTFORMATTER_MERMAID.name == "mermaid");
    assert!(rustmpeg_cli::tf_mermaid::AVTEXTFORMATTER_MERMAIDHTML.name == "mermaidhtml");
}
