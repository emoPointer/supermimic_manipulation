"""Closed-loop evaluation of the KUKA benchmark: protocols, policy client, the loop, scores and checks.

Modules, bottom up: jitter and dynamics (per-episode randomizers, pure functions of the episode seed), graph_step
(CUDA-graph env step), protocol (PROTOCOLS, seeds, shards), policy (wire format, PolicyClient, mux), report
(summarize, shard merge), privileged (ground-truth boxes and depth), run (EvalCfg, evaluate) and check (protocol
fingerprints, dynamics checks). Importing the package loads none of them.

    clab eval --protocol eval100-v2 --task square --port-file RUN/server.port --out RUN/square
    from clab.eval.run import EvalCfg, evaluate
"""
