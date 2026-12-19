{
  "id": "cacf46c6",
  "title": "Option 2: DFlash2 drafter for Qwen3.6 measured on slim, loses to MTP+shortlist",
  "tags": [],
  "status": "closed",
  "created_at": "2026-12-17T20:02:20.947Z",
  "updated_at": "2026-12-17T20:02:21.070Z"
}

2026-12-17. oneiron-dev/Qwen3.6-35B-A3B-DFlash2-GGUF qwen3.6-35b-a3b-dflash2-Q4_0_D2.gguf (sha256 3033d6bb..., matches card; /mnt/ai_models/models/qwen36-dflash2-oneiron/). Slim, first requests, 2 rounds, ~/bench36/dflash.py: MTP n3 p_min 0.15 + 32768 shortlist mean 125.5 tok/s (code 129.6, prose 119.6, json 124.2, math 128.5); DFlash2 p_min 0: n3 104.3, n5 105.7, n7 102.4. DFlash2 accepts more per round at depth 7 (math 157 vs 137) but 8-column verify on this GPU costs more than it saves (8 tokens touch ~31 unique experts vs ~21 for 4). Card's 1.82x is an RTX 4090 result. Option 2 conclusion: verify-width kernel ceiling ~3% (TODO-3737f0ff), better drafter slower; MTP+shortlist on slim is the best decode available for Qwen3.6 here.
