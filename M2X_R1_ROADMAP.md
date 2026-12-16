# M2X-R1 — Synthèse, Critique Technique & Roadmap Unifiée

> Ce document archive les recommandations M2X-R1 (proposées avec GPT-6.3 Astra) ainsi que leur **intégration pragmatique** avec l'architecture M2X v2/v3 existante (`heads/multi_head_v3.py`, `imagination_v3.py`, `memory_rag_v3.py`, `runtime_guards.py`, `surgery/vocab_dsl_v3.py`, `profiles_low_hw.py`).

## 0. Synthèse & Arbitrage Technique (Antigravity)

### Les 5 pépites à retenir en priorité absolue (meilleur ROI)
1. **Native Action Decoder + Pointer Network + Action Chunking (§3.6, §3.13, §3.7)** :
   - Sort une action structurée + index pointeur sur les entités/blocs/inventaire existants en **1 passe** (zéro hallucination d'IDs/pseudos/coordonnées, latence divisée par 5–10×). Le `LM Head` reste dédié au chat français.
2. **Mixture of LoRA Experts — MoLE (§3.4)** :
   - Beaucoup plus réaliste que du Sparse MoE complet : garde `Ministral-3-3B` intact (+30M actifs en Top-1), entraîne/remplace des experts indépendamment.
3. **Early Exit sur l'Action Decoder (§3.2)** :
   - Sortie aux couches 8 / 18 / 26 uniquement pour les actions structurées (évite le problème du KV-cache autorégressif) → jusqu'à **-69 % de calcul** sur actions simples, énorme gain sur CPU / GPU 4 Go.
4. **Entraînement Contrefactuel (§7.4)** :
   - Variantes à 1 variable près (ex. 2 bûches vs 3 bûches vs 2 bûches + 1 planche) vérifiées par le simulateur Rust.
5. **Protocole d'ablation `E00 → E18` (§12)** :
   - Chaque module activable/désactivable indépendamment, mesuré sur le benchmark gelé.

### Points à ajuster / risques à éviter
- **Compatibilité petit GPU / CPU (absent de la spec §15 qui ne vise que RTX 4070)** : les modules dans le backbone (Recurrent Depth, MoLE dynamique, Spatial Cross-Attention) cassent la compatibilité `llama.cpp` GGUF. **Stratégie** : garder les têtes externes (`multi_head_v3`, Action Decoder, Pointer) exportables en `.json`/ONNX léger (< 5 Mo), et passer sur runtime PyTorch/ONNX optimisé uniquement pour les phases avancées.
- **17 têtes auxiliaires (§4.1) → trop redondant** : on conserve nos **5 têtes orthogonales** (`wake`, `value [success, survival]`, `uncertainty`, `surprise [shock, novelty]`, `mtp`) avec pondération Kendall automatique dans `heads/multi_head_v3.py`.
- **Recurrent Depth (§3.1), Latent Reasoning (§3.5) & Hybrid SSM (§3.14)** : haut risque d'instabilité sur budget Colab → placés en **Phase R0.7+** (après validation des gains faciles R0.1–R0.4), ou hériter du SSM gratuitement via un backbone hybride (`Qwen3.5` Gated DeltaNet).
- **Neural Arithmetic (§3.8)** : utile en entraînement contrefactuel, mais on **conserve** `ResourceAuditGuard` déterministe + `M4`/`B2` comme filet de sécurité 100 % exact.
- **Ajout conservé de notre côté** : `surprise_head` (`shock` réflexe + `novelty` curiosité `F10` + priorité replay) + profils `profiles_low_hw.py` + `QAT INT4`.

### Statut d'implémentation (Plan corrigé validé)
- **M2X-R0.1 (Implémenté & vérifié)** :
  - [x] `heads/multi_head_v3.py` — 5 têtes orthogonales (`wake`, `value [success, survival]`, `uncertainty`, `surprise [shock, novelty]`, `mtp` 2 steps DSL) + équilibrage Kendall + export léger CPU.
  - [x] `heads/action_pointer_r1.py` — **Native Action Decoder** + **Pointer Network** (entités/blocs/inventaire/joueurs/coffres) + **Action Chunking** (horizon 1–4 interruptible) + convertisseur direct DSL.
- **M2X-R0.2 (Structuré & Contrefactuel)** :
  - [ ] Dataset contrefactuel & méthode d'entraînement (en attente de la proposition Astra).
  - [x] `ResourceAuditGuard` déterministe conservé en filet de sécurité 100 % exact (`runtime_guards.py`).
- **M2X-R0.3 (Efficacité CPU / Petit GPU 4 Go — Implémenté & vérifié)** :
  - [x] `surgery/vocab_dsl_v3.py` + `profiles_low_hw.py`.
  - [x] `heads/early_exit_r1.py` — Early Exit sur Action Decoder aux couches `[8, 18, 26]` (zéro impact KV-cache).
- **M2X-R0.4 (Experts — Implémenté & vérifié)** :
  - [x] `sft/mole_r1.py` — **Mixture of LoRA Experts (MoLE)** (8 experts rank 32, Top-1/Top-2 + load-balancing + z-loss, poids Ministral gelés).
- **M2X-R0.5 → R1.0 (Avancé, après ablations `E00–E10`)** :
  - Spatial 3D Encoder → Persistent Neural Memory / Fast Weights (couplé `surprise_head`) → Recurrent Depth + Latent Reasoning → Learned World Model → M2X Dreams + Muscle Memory 20 Hz.

---

## Annexe — Spécification complète M2X-R1 (archive brute)

### Architecture cible & Innovations proposées
- **Base** : Ministral 3 3B (`26` couches, `d=3072`, `ffn=9216`, `32` Q / `8` KV GQA, `RoPE+YaRN`, `RMSNorm`, `SwiGLU`, `vocab=131072`).
- **Innovations listées** :
  - `3.1` Recurrent Depth (couches 9–18 rebouclées 1–8×, Halt Gate, Step Embeddings) — ref arXiv:2502.05171
  - `3.2` Early Exit (couches 6/8/12/18/26, LayerSkip) — ref arXiv:2404.16710
  - `3.3` Sparse MoE (6 couches × 4 experts, ~4,9B total / 3,4B actif)
  - `3.4` Mixture of LoRA Experts (8 experts rank 32, ~245M total / 30,7M actif)
  - `3.5` Latent Reasoning (0–16 steps vectoriels continus `d=3072`)
  - `3.6` Native Action Decoder (`mode`, `action`, `item`, `quantity`, `direction`, `duration`, `success`)
  - `3.7` Action Chunking (horizon 4–8 actions simultanées interruptibles)
  - `3.8` Neural Arithmetic Module + entraînement contrefactuel d'inventaire
  - `3.9` Spatial Transformer 3D (`RoPE 3D`, 64 spatial tokens, cross-attention couches 4/8/12/16/20/24)
  - `3.10` Persistent Neural Memory (`128 × 3072` = 768 Kio FP16, portes lecture/écriture/oubli apprises, complémentaire à `M4`/`B2`)
  - `3.11` Multi-Token Prediction (4 têtes `t+1..t+4`)
  - `3.12` Vocabulary Surgery (`131072 → 49152` + tokens DSL atomiques)
  - `3.13` Pointer Network (sélection directe entités/blocs/inventaire/joueurs/coffres) — ref arXiv:1506.03134
  - `3.14` Hybrid Transformer–SSM (`TransformerBlock(x) + α × SSM(x, state)`)
  - `4.1` M2X Cortex Multi-Head + `4.2` Learned World Model + `4.3` Adaptive Compute
  - `9.1` M2X Dreams (boucle offline) + `9.2` Skill Invention + `9.3` Muscle Memory (10M–50M)

### Roadmap progressive M2X-R0.1 → M2X-R1.0 & Ablations `E00–E18`
- **R0.1 Neural Control** : poids HF + réf PyTorch + 5 têtes auxiliaires + Action Decoder + Pointer Network
- **R0.2 Structured Intelligence** : Contrefactuel + Inventory Delta + Action Chunking + Calibration
- **R0.3 Efficient Intelligence** : Early Exit (Action Decoder) + Vocab Surgery + MTP + QAT/CPU
- **R0.4 Expert Intelligence** : Single LoRA → Mixture of LoRA Experts (MoLE)
- **R0.5 Spatial Intelligence** : Encodeur 3D + Spatial Cross-Attention + Spatial Pointer
- **R0.6 Persistent Intelligence** : Persistent Neural Memory / Fast Weights (couplé `surprise_head`)
- **R0.7 Recurrent Intelligence** : Recurrent Depth + Latent Reasoning
- **R0.8 Predictive Intelligence** : Learned World Model + Value-Based Selection
- **R0.9 Autonomous Learning** : M2X Dreams + Skill Invention + Muscle Memory (20 Hz)
- **R1.0 Unified** : Fusion des briques validées par ablations `E00–E18` + déploiement optimisé
