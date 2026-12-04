# Candidate Rust API baseline

The two target directories contain all thirteen public library inventories.
`manifest.json` records the initial completed capture and per-file hashes;
`checkpoint-identities.json` pins semantic checkpoint IDs independently of API
signatures. See the [review decisions and reproduction](../API_REVIEW.md).

This baseline supports release review; it does not itself declare the provisional
workspace stable. CI compares new output with these files, retaining auto traits
and derived implementations. Do not replace these files merely to make CI green.
