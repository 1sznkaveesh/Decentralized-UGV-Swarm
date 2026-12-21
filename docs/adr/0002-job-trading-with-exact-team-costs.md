# ADR-0002: Allocate delivery jobs by trading with exact team costs

## Status
Accepted (2026-12-21)

## Context
Three bots must split the box-pushing jobs (route segments) with no central planner, minimising the team's total energy. We chose bidding. Three designs were tried in turn:

1. **A simplified CBBA** (consensus-based bundle algorithm): each bot bids its marginal cost and outbid bots drop the job and everything after it. When all bots re-bid in the same tick, it oscillated forever.
2. **Trading on single-job bids** (TraderBots style): a bot takes a job if its marginal cost is lower than the holder's bid. With turn-taking it settled, but often on a poor local optimum, because no single move helped. A "whole box" bid added on top used artificial bids, so two bots kept taking the same jobs from each other.
3. **Trading with exact team costs** (chosen).

## Decision
- Every bot uses the same energy model and sees the others' poses and job orders, so any bot can compute any other bot's plan cost exactly.
- A take-over (one job, or all remaining steps of one box) happens only if the team total drops by more than `min_trade_gain` (0.5). That is: my extra cost < what the holders save.
- An unclaimed job goes to the bot that can add it most cheaply (every bot computes the same answer).
- The newest claim on a job wins (same tick: the lower id). A started job is locked.
- Bots take turns (tick slot by id). A bot's order must not make bots wait on each other in a loop.

## Consequences
- Every trade strictly lowers the team total, so trading always stops (about 10 ticks in practice, 40 at most).
- Over 100 random layouts, the settled plans average 46.8 energy against 46.0 for the central optimum.
- Each bot plans for the others, which costs compute: exact DP over subsets for up to 9 jobs per bot. That is fine for 3 bots and 3 boxes. Scaling to more bots and boxes needs approximation; this is a candidate for RL.
- Swaps and moves of several jobs between bots are not tried, so some layouts still end in a local optimum.
