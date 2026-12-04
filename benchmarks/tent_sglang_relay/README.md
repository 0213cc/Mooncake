# SGLang inference with TENT GPU relay

This experiment compares direct GDR reads with an opt-in second hop through a TP peer on the same node. Both arms use the Mooncake Unified external linker, the same native scatter reader, the same two RDMA NICs per TP pair, and a DRAM-only Store. The relay policy accepts remote page-layer reads of at least 512 KiB to the first GPU in each pair. The second TP rank reads directly. The comparison measures this routing rule with both GPU ranks serving inference.

The [December 4, 2026 report](results/2026-12-04/README.md) includes client latency, per-rank traffic, and GPU isolation measurements.

## Serving configuration

| Component | Configuration |
| --- | --- |
| Inference | Two SGLang TP=2 replicas, physical GPU pairs 0/1 and 2/3, DeepSeek-V2-Lite-Chat |
| Storage | Dedicated master and two positive-capacity segments, 128 MiB on the inference node and 112 GiB on the storage node |
| KV layout | BF16 MLA, 512 tokens/page, 27 layers, 589824 bytes in one layer of one page, 65536 GPU-cache tokens per instance |
| Routes | Both NICs available in both arms. Relay uses physical 1→0 and 3→2. Each rank process uses its own visible CUDA ordinals. |
| SGLang | Source snapshot `611a703`, Unified external linker with the `mooncake` backend, FlashInfer, greedy generation, decode CUDA graphs |

`MC_STORE_TENT_NATIVE_RANGE_READS=1` opts the blocking Store `BatchTransferReadRanges` path into native scatter. This allows TENT to apply its GPU read relay policy to the linker's ranged gets. The call holds the GPU destination until every fragment reports a terminal state. If a transport stops reporting completions, this opt-in synchronous wait can block. The launcher sets this option in both arms. The `gpu_read_relay` entry in `engine.json` is the treatment.

## Replay

The input is `FAST25-release/traces/conversation_trace.jsonl` with SHA-256 `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df`. Select every row in the first 600 seconds with 2048–8192 input tokens. This gives 503 requests and 500 distinct token sequences. A deterministic 512-token block represents each anonymized prefix hash. The offered arrivals follow the original timestamps, including their bursts. Generation uses the recorded output length capped at 16 tokens to emphasize prefill and KV restore. Each arm issues the same 503 requests twice, with instance assignments reversed in the second 600-second window. Naturally shared device prefixes continue to count as device hits.

Client TTFT runs from dispatch of the HTTP request to the first streamed event with a positive completion-token count. E2E ends at stream completion. TPOT uses the interval from the first to the last generated token divided by the number of subsequent tokens. The per-request log also records dispatch lag, cache-hit breakdown, output length and output-token digest. `evidence.py` joins successful byte counts from each serving rank with the Store's single-DRAM-replica descriptors and counts TENT relay admissions by timestamp and byte length. Querying placement happens outside the timed windows. `audit_gpus.py` samples GPU processes every five seconds and checks ownership against the two serving process groups and the experiment's local segment holder.

## Running

Use a patched Store built with CUDA and TENT and a SGLang installation that exposes `--enable-unified-cache-external-linker`. Copy these scripts and the trace to a fresh `$RELAY_ROOT` on the inference node. Copy `segments.py` and the storage-side TENT configuration to a fresh directory on the other node. Use an isolated master with P2P metadata, `--enable_offload=false`, and dedicated RPC and admin ports.

1. Create `$RELAY_ROOT/overlay/mooncake` with the matching Python package and a symlink for `mooncake._store` pointing to the patched `_store` in `$TENT_BUILD/mooncake-integration`. Each TP process verifies the resolved library directory at startup. Set `TENT_LIBS` to the build, RDMA, CUDA and Store runtime library search path.
2. Launch `segments.py DIRECTORY HOST MASTER NIC_LIST CAPACITY_MIB` once on each node with `MC_USE_TENT=1` and a per-node `MC_TENT_CONF`. Use `128` and `114688` MiB respectively. Wait for both `segment.ready` files and verify both mounted endpoints using the experiment master's `get_segments_detail` API. Keep the segment holders alive through both arms.
3. Export `RELAY_ROOT`, `TENT_BUILD`, `TENT_LIBS`, `SGLANG_ENV`, `SGLANG_SITE` (its site-packages), `SGLANG_SOURCE` (the SGLang `python` directory), `MODEL_PATH`, `JIT_CACHE`, `INFERENCE_IP`, `MASTER_PORT`, `PORT_A` and `PORT_B`. Create separate `relay` and `direct` directories. `worker.sh` contains the GPU/NIC pairings used on the test hardware.
4. From the arm directory launch `setsid bash "$RELAY_ROOT/worker.sh" "$ARM" A >A.log 2>&1 & echo $! >A.pid` and do the same for B. Wait for both `/health` endpoints. Start `audit_gpus.py ARM_DIR LOCAL_HOLDER_PID` before formal replay. Its stop file is `ARM_DIR/audit.stop`.
5. Run `replay.py TRACE ARM_DIR --ports PORT_A PORT_B --smoke`, then `evidence.py ARM_DIR LOCAL_HOLDER_DIR STORAGE_IP smoke >ARM_DIR/smoke-evidence.json`. Verify positive remote bytes in both arms and positive relay admissions in the relay arm. Repeat these commands without `--smoke` and with `formal` as the evidence selector for the timed run. Save `formal-evidence.json`. Stop the audit after collection.
6. Stop the experiment's serving groups. Run `reset.py ADMIN MASTER INFERENCE_IP NICS MODEL LOCAL_SEGMENT REMOTE_SEGMENT` against the dedicated master. It checks both segment identities and the model's key pattern, deletes the named keys and verifies that the master is empty. Launch fresh workers for the second arm. After the last arm, stop the two holders via their `segment.stop` files, then stop the experiment master.
7. Run `archive.py ARM_DIR RESULTS/ARM` on the inference node for each arm. Run `python3 analyze.py RESULTS` on either node. The archive includes request-level measurements, placement and route totals, and GPU audit samples. The analysis checks the paired inputs, arrivals, routing and output lengths, then calculates latency quantiles and a paired 30-second arrival-block bootstrap interval for each TTFT quantile difference.

`bash timed_arm.sh ARM LOCAL_HOLDER_DIR STORAGE_IP TRACE` automates worker startup, both replays, route verification, and GPU sampling for an arm. Use `python3 plot.py RESULTS latency.png` to draw the empirical latency distributions from the archived requests.

For the post-run byte check, keep the last arm's Store keys and both holders alive after stopping the servers. Run `check_pages.py LAST_ARM_DIR LOCAL_HOLDER_DIR/placements.json STORAGE_IP INSTANCE` for A and B with each arm's `MC_TENT_CONF`, `CUDA_VISIBLE_DEVICES`, `MOONCAKE_DEVICE`, and the same native Store environment. Each process samples eight remote pages read by that instance in the last repeat window, gets their whole-object reference bytes, and restores all 27 layers into registered GPU memory through the linker's ranged-read API. Verify identical content hashes between routes and reconcile the relay admission log against the number of checked bytes, then clear the keys.
