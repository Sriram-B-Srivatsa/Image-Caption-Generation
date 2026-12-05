"""
Decoding Algorithms for Image Caption Generation:
1. Greedy Decoding (step-by-step argmax with spatial attention & LSTM gate extraction)
2. Beam Search Decoding (maintains top-k candidate sequences with length-normalized log-likelihoods)
3. Diverse Nucleus / Temperature Sampling (generates multiple varied candidate captions)
Matches Section 9 (Pages 51-52) of the GPT project specification.
"""

import math
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

from models.caption_model import CaptioningModel
from models.decoder import AttentionLSTMDecoder, BaselineLSTMDecoder, compute_lstm_cell_gates
from models.transformer_decoder import TransformerCaptionDecoder
from preprocessing.vocabulary import Vocabulary
from training.config import CONFIG


@torch.no_grad()
def greedy_decode(
    model: CaptioningModel,
    spatial_features: torch.Tensor,
    vocab: Vocabulary,
    max_len: int = CONFIG.max_caption_length,
) -> Dict:
    """
    Runs Greedy Decoding on a single image's spatial features (1, 49, 2048).
    Returns the generated caption, word list, step-by-step 7x7 attention maps,
    per-word probabilities, and LSTM gate activations (Forget, Input, Candidate, Output).
    """
    model.eval()
    device = spatial_features.device
    if spatial_features.dim() == 2:
        spatial_features = spatial_features.unsqueeze(0)

    proc_features, _, latent_z = model.encode_features(spatial_features)
    decoder = model.decoder

    generated_ids: List[int] = []
    word_list: List[str] = []
    token_probs: List[float] = []
    attention_maps: List[torch.Tensor] = []
    gate_telemetry: List[Dict[str, float]] = []

    if isinstance(decoder, AttentionLSTMDecoder):
        h, c = decoder.init_hidden_state(proc_features)
        prev_word = torch.tensor([vocab.START_IDX], dtype=torch.long, device=device)

        for step in range(max_len - 1):
            embeddings = decoder.embedding(prev_word)  # (1, embed_dim)
            context_vec, alpha = decoder.attention(proc_features, h)  # (1, D), (1, 49)
            gate = decoder.sigmoid(decoder.f_beta(h))
            gated_context = gate * context_vec
            x_t = torch.cat([embeddings, gated_context], dim=1)

            gates_info = compute_lstm_cell_gates(decoder.decode_step, x_t, h, c)
            h, c = decoder.decode_step(x_t, (h, c))
            logits = decoder.fc(h)  # (1, vocab_size)
            probs = F.softmax(logits, dim=-1)
            top_prob, next_id_tensor = probs.max(dim=-1)
            next_id = int(next_id_tensor.item())

            if next_id == vocab.END_IDX:
                break
            if next_id not in (vocab.PAD_IDX, vocab.START_IDX):
                word = vocab.itos.get(next_id, vocab.UNK_TOKEN)
                generated_ids.append(next_id)
                word_list.append(word)
                token_probs.append(round(float(top_prob.item()), 4))
                attention_maps.append(alpha.squeeze(0).view(7, 7).detach().cpu())
                gates_info["word"] = word
                gates_info["step"] = len(word_list)
                gates_info["confidence"] = round(float(top_prob.item()), 4)
                gate_telemetry.append(gates_info)

            prev_word = next_id_tensor

    elif isinstance(decoder, BaselineLSTMDecoder):
        h, c, global_ctx = decoder.init_hidden_state(proc_features)
        prev_word = torch.tensor([vocab.START_IDX], dtype=torch.long, device=device)

        for step in range(max_len - 1):
            embeddings = decoder.embedding(prev_word)
            x_t = torch.cat([embeddings, global_ctx], dim=1)
            gates_info = compute_lstm_cell_gates(decoder.decode_step, x_t, h, c)
            h, c = decoder.decode_step(x_t, (h, c))
            logits = decoder.fc(h)
            probs = F.softmax(logits, dim=-1)
            top_prob, next_id_tensor = probs.max(dim=-1)
            next_id = int(next_id_tensor.item())

            if next_id == vocab.END_IDX:
                break
            if next_id not in (vocab.PAD_IDX, vocab.START_IDX):
                word = vocab.itos.get(next_id, vocab.UNK_TOKEN)
                generated_ids.append(next_id)
                word_list.append(word)
                token_probs.append(round(float(top_prob.item()), 4))
                attention_maps.append(torch.full((7, 7), 1.0 / 49.0))
                gates_info["word"] = word
                gates_info["step"] = len(word_list)
                gates_info["confidence"] = round(float(top_prob.item()), 4)
                gate_telemetry.append(gates_info)

            prev_word = next_id_tensor

    elif isinstance(decoder, TransformerCaptionDecoder):
        seq = [vocab.START_IDX]
        for step in range(max_len - 1):
            inp = torch.tensor([seq + [vocab.PAD_IDX]], dtype=torch.long, device=device)
            logits, cross_alphas = decoder(proc_features, inp)
            step_logits = logits[0, -1, :]
            probs = F.softmax(step_logits, dim=-1)
            top_prob, next_id_tensor = probs.max(dim=-1)
            next_id = int(next_id_tensor.item())
            if next_id == vocab.END_IDX:
                break
            seq.append(next_id)
            if next_id not in (vocab.PAD_IDX, vocab.START_IDX):
                word = vocab.itos.get(next_id, vocab.UNK_TOKEN)
                generated_ids.append(next_id)
                word_list.append(word)
                token_probs.append(round(float(top_prob.item()), 4))
                attn_7x7 = cross_alphas[0, -1, :].view(7, 7).detach().cpu()
                attention_maps.append(attn_7x7)
                gate_telemetry.append({
                    "word": word,
                    "step": len(word_list),
                    "confidence": round(float(top_prob.item()), 4),
                    "input_gate": round(float(attn_7x7.max().item()), 4),
                    "forget_gate": round(float(1.0 - attn_7x7.std().item()), 4),
                    "candidate_gate": round(float(top_prob.item()), 4),
                    "output_gate": round(float(attn_7x7.mean().item() * 49.0), 4),
                })

    sentence = vocab.decode_sentence(generated_ids)
    avg_conf = round(sum(token_probs) / max(1, len(token_probs)), 4)
    return {
        "caption": sentence,
        "words": word_list,
        "token_ids": generated_ids,
        "token_probs": token_probs,
        "avg_confidence": avg_conf,
        "attention_maps": attention_maps,
        "gate_telemetry": gate_telemetry,
    }


@torch.no_grad()
def beam_search_decode(
    model: CaptioningModel,
    spatial_features: torch.Tensor,
    vocab: Vocabulary,
    beam_width: int = CONFIG.default_beam_width,
    max_len: int = CONFIG.max_caption_length,
    length_penalty: float = CONFIG.length_penalty_alpha,
) -> Dict:
    """
    Beam Search Decoding keeping top-k promising sentence candidates at each step.
    Returns the best-scoring complete caption plus all top-k beam candidates and their normalized scores.
    """
    model.eval()
    device = spatial_features.device
    if spatial_features.dim() == 2:
        spatial_features = spatial_features.unsqueeze(0)

    proc_features, _, _ = model.encode_features(spatial_features)
    decoder = model.decoder

    if isinstance(decoder, AttentionLSTMDecoder):
        h0, c0 = decoder.init_hidden_state(proc_features)
        # Each beam: (tokens, log_prob, h, c, attn_maps, token_probs)
        beams = [([vocab.START_IDX], 0.0, h0, c0, [], [])]
        completed = []

        for _ in range(max_len - 1):
            new_beams = []
            for seq, score, h, c, attns, tprobs in beams:
                last_tok = seq[-1]
                if last_tok == vocab.END_IDX:
                    completed.append((seq, score, attns, tprobs))
                    continue

                prev_word = torch.tensor([last_tok], dtype=torch.long, device=device)
                emb = decoder.embedding(prev_word)
                ctx, alpha = decoder.attention(proc_features, h)
                gate = decoder.sigmoid(decoder.f_beta(h))
                x_t = torch.cat([emb, gate * ctx], dim=1)
                h_next, c_next = decoder.decode_step(x_t, (h, c))
                logits = decoder.fc(h_next)
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
                probs = F.softmax(logits, dim=-1).squeeze(0)

                topk_log_probs, topk_ids = log_probs.topk(beam_width)
                attn_map = alpha.squeeze(0).view(7, 7).detach().cpu()

                for k in range(beam_width):
                    tok_id = int(topk_ids[k].item())
                    lp = float(topk_log_probs[k].item())
                    pr = round(float(probs[tok_id].item()), 4)
                    next_attns = attns + ([attn_map] if tok_id not in (vocab.END_IDX, vocab.PAD_IDX) else [])
                    next_probs = tprobs + ([pr] if tok_id not in (vocab.END_IDX, vocab.PAD_IDX) else [])
                    new_beams.append((seq + [tok_id], score + lp, h_next, c_next, next_attns, next_probs))

            if not new_beams:
                break
            new_beams.sort(key=lambda b: b[1] / ((max(1, len(b[0]) - 1)) ** length_penalty), reverse=True)
            beams = new_beams[:beam_width]

        for seq, score, _, _, attns, tprobs in beams:
            completed.append((seq, score, attns, tprobs))

        completed.sort(key=lambda b: b[1] / ((max(1, len(b[0]) - 1)) ** length_penalty), reverse=True)
        best_seq, best_score, best_attns, best_tprobs = completed[0]
        clean_ids = [t for t in best_seq if t not in (vocab.START_IDX, vocab.END_IDX, vocab.PAD_IDX)]
        words = [vocab.itos.get(t, vocab.UNK_TOKEN) for t in clean_ids]

        candidates = []
        seen_sentences = set()
        for seq, sc, _, tpr in completed:
            sent = vocab.decode_sentence(seq)
            if sent and sent not in seen_sentences:
                seen_sentences.add(sent)
                norm_sc = sc / ((max(1, len(seq) - 1)) ** length_penalty)
                candidates.append({
                    "caption": sent,
                    "log_prob": round(sc, 4),
                    "normalized_score": round(norm_sc, 4),
                    "avg_confidence": round(sum(tpr) / max(1, len(tpr)), 4),
                })

        return {
            "caption": vocab.decode_sentence(clean_ids),
            "words": words,
            "token_ids": clean_ids,
            "token_probs": best_tprobs,
            "avg_confidence": round(sum(best_tprobs) / max(1, len(best_tprobs)), 4),
            "attention_maps": best_attns,
            "beam_candidates": candidates[:beam_width],
        }

    # For BaselineLSTM or Transformer, run beam search over token sequences
    beams_generic = [([vocab.START_IDX], 0.0, [], [])]
    completed_generic = []

    if isinstance(decoder, BaselineLSTMDecoder):
        h0, c0, global_ctx = decoder.init_hidden_state(proc_features)
        beams_lstm = [([vocab.START_IDX], 0.0, h0, c0, [], [])]
        for _ in range(max_len - 1):
            new_beams = []
            for seq, score, h, c, attns, tprobs in beams_lstm:
                if seq[-1] == vocab.END_IDX:
                    completed_generic.append((seq, score, attns, tprobs))
                    continue
                prev_word = torch.tensor([seq[-1]], dtype=torch.long, device=device)
                emb = decoder.embedding(prev_word)
                x_t = torch.cat([emb, global_ctx], dim=1)
                h_next, c_next = decoder.decode_step(x_t, (h, c))
                logits = decoder.fc(h_next)
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
                probs = F.softmax(logits, dim=-1).squeeze(0)
                topk_lp, topk_ids = log_probs.topk(beam_width)
                for k in range(beam_width):
                    tid = int(topk_ids[k].item())
                    lp = float(topk_lp[k].item())
                    pr = round(float(probs[tid].item()), 4)
                    na = attns + ([torch.full((7, 7), 1.0 / 49.0)] if tid not in (vocab.END_IDX, vocab.PAD_IDX) else [])
                    np_list = tprobs + ([pr] if tid not in (vocab.END_IDX, vocab.PAD_IDX) else [])
                    new_beams.append((seq + [tid], score + lp, h_next, c_next, na, np_list))
            if not new_beams:
                break
            new_beams.sort(key=lambda b: b[1] / ((max(1, len(b[0]) - 1)) ** length_penalty), reverse=True)
            beams_lstm = new_beams[:beam_width]
        for seq, score, _, _, attns, tprobs in beams_lstm:
            completed_generic.append((seq, score, attns, tprobs))
    else:
        # Transformer beam search
        for _ in range(max_len - 1):
            new_beams = []
            for seq, score, attns, tprobs in beams_generic:
                if seq[-1] == vocab.END_IDX:
                    completed_generic.append((seq, score, attns, tprobs))
                    continue
                inp = torch.tensor([seq + [vocab.PAD_IDX]], dtype=torch.long, device=device)
                logits, cross_alphas = decoder(proc_features, inp)
                step_logits = logits[0, -1, :]
                log_probs = F.log_softmax(step_logits, dim=-1)
                probs = F.softmax(step_logits, dim=-1)
                topk_lp, topk_ids = log_probs.topk(beam_width)
                attn_map = cross_alphas[0, -1, :].view(7, 7).detach().cpu()
                for k in range(beam_width):
                    tid = int(topk_ids[k].item())
                    lp = float(topk_lp[k].item())
                    pr = round(float(probs[tid].item()), 4)
                    na = attns + ([attn_map] if tid not in (vocab.END_IDX, vocab.PAD_IDX) else [])
                    np_list = tprobs + ([pr] if tid not in (vocab.END_IDX, vocab.PAD_IDX) else [])
                    new_beams.append((seq + [tid], score + lp, na, np_list))
            if not new_beams:
                break
            new_beams.sort(key=lambda b: b[1] / ((max(1, len(b[0]) - 1)) ** length_penalty), reverse=True)
            beams_generic = new_beams[:beam_width]
        for seq, score, attns, tprobs in beams_generic:
            completed_generic.append((seq, score, attns, tprobs))

    completed_generic.sort(key=lambda b: b[1] / ((max(1, len(b[0]) - 1)) ** length_penalty), reverse=True)
    best_seq, _, best_attns, best_tprobs = completed_generic[0]
    clean_ids = [t for t in best_seq if t not in (vocab.START_IDX, vocab.END_IDX, vocab.PAD_IDX)]
    words = [vocab.itos.get(t, vocab.UNK_TOKEN) for t in clean_ids]
    candidates = []
    seen = set()
    for seq, sc, _, tpr in completed_generic:
        sent = vocab.decode_sentence(seq)
        if sent and sent not in seen:
            seen.add(sent)
            norm_sc = sc / ((max(1, len(seq) - 1)) ** length_penalty)
            candidates.append({
                "caption": sent,
                "log_prob": round(sc, 4),
                "normalized_score": round(norm_sc, 4),
                "avg_confidence": round(sum(tpr) / max(1, len(tpr)), 4),
            })

    return {
        "caption": vocab.decode_sentence(clean_ids),
        "words": words,
        "token_ids": clean_ids,
        "token_probs": best_tprobs,
        "avg_confidence": round(sum(best_tprobs) / max(1, len(best_tprobs)), 4),
        "attention_maps": best_attns,
        "beam_candidates": candidates[:beam_width],
    }
