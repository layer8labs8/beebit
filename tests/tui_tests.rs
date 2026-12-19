//! Tab completion in `beebit tui` (the matching itself; key handling is per-platform console code).

use beebit::tui::tui_completions;

#[test]
fn tab_completes_commands_models_and_profiles() {
    let models = vec!["Qwen3-0.6B-Q4_0".to_string(), "qwen2.5-0.5b".to_string(), "llama3.2-1b".to_string()];
    assert_eq!(tui_completions("/st", &models), vec!["/status"]);
    assert_eq!(tui_completions("/mod", &models), vec!["/model ", "/models"]);
    assert_eq!(tui_completions("/Q", &models), vec!["/quit"]);
    assert_eq!(tui_completions("/model qw", &models), vec!["/model Qwen3-0.6B-Q4_0", "/model qwen2.5-0.5b"]);
    assert_eq!(tui_completions("/model LL", &models), vec!["/model llama3.2-1b"]);
    assert_eq!(tui_completions("/thermal b", &models), vec!["/thermal balanced"]);
    assert!(tui_completions("/pull qwen3", &models).contains(&"/pull qwen3-0.6b".to_string()));
    assert!(tui_completions("hello", &models).is_empty(), "plain chat text is never completed");
    assert!(tui_completions("/status x", &models).is_empty());
    assert!(tui_completions("/nothing", &models).is_empty());
}
