# Architecture - v211 Enhanced

## Modular Design
- `data.py`: Synthetic OHLC generation with asset-class specific volatility (including AI, modular, RWA).
- `strategies.py`: Multi-factor signal generation with per-asset-class weights and regime adaptation, now with Mass Index and DPO proxies.
- `security.py`: Zero-trust utilities - rate limiting, circuit breaker, OHLC validation (with entropy/continuity), secret redaction, HMAC-chained AuditLog with Merkle root.
- `cli.py`: Demo entrypoint with security gates.

## Security Architecture
Zero-trust principles:
- Input sanitization and secret redaction (expanded for L2/L3, restaking, MEV, AI agents, modular DA, RWA, autonomous trader wallets, Sui, Movement).
- Strict OHLC/volume sanity, continuity, entropy, and spike checks.
- Rate limiter + circuit breaker for external calls (synthetic by default).
- Tamper-evident AuditLog with sequence, prev_hash, HMAC rotation, optional encryption stub for sensitive events.
- No live keys, no order execution, no withdrawal scopes.

Inspired by AI-agent harness patterns from zeekiankok92 for safe, gated development.
