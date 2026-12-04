//! Export the source-controlled exact-checkpoint catalogue; no model downloads.
#[path = "support/catalogue_json.rs"]
mod catalogue;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "{}",
        serde_json::to_string_pretty(&catalogue::catalogue_json())?
    );
    Ok(())
}
