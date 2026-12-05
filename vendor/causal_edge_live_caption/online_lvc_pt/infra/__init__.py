"""The only place where pretrained weights are loaded (AGENTS.md §3b.1).

Every model here is frozen (eval, requires_grad=False) and carries a `ModelProvenance` record (name, source,
pinned revision, license, weights sha256, pretraining data) that is written next to anything it produces."""
