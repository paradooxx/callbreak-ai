import argparse
import ctypes
import math
import os
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CBNN_MAGIC = 0x43424E4E
CBNN_VERSION = 1
CB_OBS_DIM = 508
CB_ACTION_DIM = 60
POOL_MAX = 8


class PolicyValueNet(nn.Module):
    def __init__(self, obs_dim: int = CB_OBS_DIM, hidden_dim: int = 256, action_dim: int = CB_ACTION_DIM):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        for layer in (self.fc1, self.fc2, self.actor, self.critic):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        h = torch.tanh(self.fc1(obs))
        h = torch.tanh(self.fc2(h))
        logits = self.actor(h)
        masked_logits = logits.masked_fill(mask == 0, -1e9)
        probs = F.softmax(masked_logits, dim=-1)
        # Ensure exact zero probability on illegal actions
        probs = probs * mask.float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        value = self.critic(h).squeeze(-1)
        return probs, value


def save_cbnn(path: str, model: PolicyValueNet) -> None:
    layers = [model.fc1, model.fc2, model.actor, model.critic]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Iii", CBNN_MAGIC, CBNN_VERSION, len(layers)))
        for layer in layers:
            in_dim = layer.in_features
            out_dim = layer.out_features
            f.write(struct.pack("<ii", in_dim, out_dim))
            w = layer.weight.detach().cpu().numpy().astype("<f4", copy=False)
            b = layer.bias.detach().cpu().numpy().astype("<f4", copy=False)
            f.write(np.ascontiguousarray(w).tobytes())
            f.write(np.ascontiguousarray(b).tobytes())


def load_cbnn(path: str, model: PolicyValueNet, device: torch.device) -> bool:
    if not os.path.isfile(path):
        return False
    layers = [model.fc1, model.fc2, model.actor, model.critic]
    with open(path, "rb") as f:
        hdr = f.read(12)
        if len(hdr) < 12:
            return False
        magic, ver, num_layers = struct.unpack("<Iii", hdr)
        if magic != CBNN_MAGIC or ver != CBNN_VERSION or num_layers != len(layers):
            return False
        for layer in layers:
            dims = f.read(8)
            if len(dims) < 8:
                return False
            in_dim, out_dim = struct.unpack("<ii", dims)
            if in_dim != layer.in_features or out_dim != layer.out_features:
                return False
            w_bytes = out_dim * in_dim * 4
            b_bytes = out_dim * 4
            w_buf = f.read(w_bytes)
            b_buf = f.read(b_bytes)
            if len(w_buf) < w_bytes or len(b_buf) < b_bytes:
                return False
            w_arr = np.frombuffer(w_buf, dtype="<f4").reshape(out_dim, in_dim).copy()
            b_arr = np.frombuffer(b_buf, dtype="<f4").copy()
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(w_arr).to(device))
                layer.bias.copy_(torch.from_numpy(b_arr).to(device))
    return True


def read_c_meta_rounds(bin_path: str) -> int:
    meta_path = bin_path + ".meta"
    if not os.path.isfile(meta_path):
        return 0
    with open(meta_path, "rb") as f:
        data = f.read(12)
        if len(data) < 12:
            return 0
        magic, ver, total_rounds = struct.unpack("<Iii", data)
        if magic == 0x4342544D and ver == 1:
            return int(total_rounds)
    return 0


def load_vec_env_lib(root: Path):
    candidates = [
        root / "build" / "callbreak_env.dll",
        root / "build" / "libcallbreak_env.so",
        root / "build" / "callbreak_env.so",
        root / "build" / "callbreak_env.dylib",
    ]
    lib_path = next((p for p in candidates if p.is_file()), None)
    if lib_path is None:
        raise FileNotFoundError(
            "Could not find callbreak_env shared library in build/. "
            "Build it with: cmake --build build --target callbreak_env"
        )

    lib = ctypes.CDLL(str(lib_path))

    f32_ptr = ctypes.POINTER(ctypes.c_float)
    u8_ptr = ctypes.POINTER(ctypes.c_uint8)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)

    lib.cb_vec_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.cb_vec_create.restype = ctypes.c_void_p

    lib.cb_vec_destroy.argtypes = [ctypes.c_void_p]
    lib.cb_vec_destroy.restype = None

    lib.cb_vec_reset_all.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.cb_vec_reset_all.restype = None

    lib.cb_vec_prepare_learner_or_random.argtypes = [ctypes.c_void_p, f32_ptr, u8_ptr, u8_ptr]
    lib.cb_vec_prepare_learner_or_random.restype = ctypes.c_int

    lib.cb_vec_get_inputs.argtypes = [ctypes.c_void_p, f32_ptr, u8_ptr, i32_ptr]
    lib.cb_vec_get_inputs.restype = ctypes.c_int

    lib.cb_vec_step_actions.argtypes = [ctypes.c_void_p, i32_ptr]
    lib.cb_vec_step_actions.restype = ctypes.c_int

    lib.cb_vec_get_results.argtypes = [ctypes.c_void_p, f32_ptr, f32_ptr, u8_ptr, i32_ptr, i32_ptr]
    lib.cb_vec_get_results.restype = None

    lib.cb_vec_obs_dim.argtypes = []
    lib.cb_vec_obs_dim.restype = ctypes.c_int
    lib.cb_vec_action_dim.argtypes = []
    lib.cb_vec_action_dim.restype = ctypes.c_int

    return lib


def main():
    parser = argparse.ArgumentParser(description="Vectorized GPU PPO Trainer for Callbreak")
    parser.add_argument("--rounds", type=int, default=50000, help="Rounds to train in this session")
    parser.add_argument("--envs", type=int, default=512, help="Parallel vectorized environments per batch")
    parser.add_argument("--threads", type=int, default=8, help="C worker threads for env stepping/encoding")
    parser.add_argument("--warmup", type=int, default=-1, help="Warmup rounds vs RandomBot (-1 = auto)")
    parser.add_argument("--epochs", type=int, default=4, help="PPO epochs per batch")
    parser.add_argument("--minibatch", type=int, default=1024, help="PPO mini-batch size (transitions)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial Adam learning rate")
    parser.add_argument("--ent", type=float, default=0.02, help="Initial entropy coefficient")
    parser.add_argument("--clip", type=float, default=0.2, help="PPO clip epsilon")
    parser.add_argument("--vcoef", type=float, default=0.5, help="Critic value loss weight")
    parser.add_argument("--ckpt-every", type=int, default=2048, help="Save & add self-play checkpoint interval (rounds)")
    parser.add_argument("--log-every", type=int, default=1024, help="Log metrics interval (rounds)")
    parser.add_argument("--out", type=str, default="models/callbreak_latest.bin", help="Output CBNN weights path")
    parser.add_argument("--pt", type=str, default="models/callbreak_gpu.pt", help="GPU checkpoint bundle path")
    parser.add_argument("--fresh", action="store_true", help="Start fresh from random weights")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    root = Path(__file__).resolve().parent.parent
    lib = load_vec_env_lib(root)
    assert lib.cb_vec_obs_dim() == CB_OBS_DIM
    assert lib.cb_vec_action_dim() == CB_ACTION_DIM

    os.makedirs(os.path.dirname(args.out) or "models", exist_ok=True)
    os.makedirs(os.path.dirname(args.pt) or "models", exist_ok=True)

    learner = PolicyValueNet().to(device)
    opp_net = PolicyValueNet().to(device)
    opp_net.eval()
    optimizer = torch.optim.Adam(learner.parameters(), lr=args.lr)

    start_round = 0
    pool_states = []
    resumed_desc = "fresh random weights"

    if not args.fresh:
        if os.path.isfile(args.pt):
            ckpt = torch.load(args.pt, map_location=device, weights_only=False)
            learner.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_round = int(ckpt.get("total_rounds", 0))
            pool_states = ckpt.get("pool", [])
            resumed_desc = f"{args.pt} (round {start_round}, pool {len(pool_states)})"
        elif os.path.isfile(args.out) and load_cbnn(args.out, learner, device):
            start_round = read_c_meta_rounds(args.out)
            pool_states = [{k: v.detach().cpu().clone() for k, v in learner.state_dict().items()}]
            resumed_desc = f"{args.out} (imported CBNN round {start_round})"

    warmup_rounds = args.warmup
    if warmup_rounds < 0:
        warmup_rounds = 0 if (start_round > 0 and len(pool_states) > 0) else (args.rounds // 4)

    num_envs = max(1, args.envs)
    vec_env = lib.cb_vec_create(num_envs, args.threads, ctypes.c_uint64(args.seed))
    if not vec_env:
        raise RuntimeError("Failed to create VecCallbreakEnv")

    obs_buf = np.zeros((num_envs, CB_OBS_DIM), dtype=np.float32)
    mask_buf = np.zeros((num_envs, CB_ACTION_DIM), dtype=np.uint8)
    done_buf = np.zeros((num_envs,), dtype=np.uint8)
    seat_buf = np.zeros((num_envs,), dtype=np.int32)
    act_buf = np.zeros((num_envs,), dtype=np.int32)

    rew_buf = np.zeros((num_envs,), dtype=np.float32)
    score_buf = np.zeros((num_envs,), dtype=np.float32)
    win_buf = np.zeros((num_envs,), dtype=np.uint8)
    bid_buf = np.zeros((num_envs,), dtype=np.int32)
    trick_buf = np.zeros((num_envs,), dtype=np.int32)

    obs_ptr = obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    mask_ptr = mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    done_ptr = done_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    seat_ptr = seat_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    act_ptr = act_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    rew_ptr = rew_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    score_ptr = score_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    win_ptr = win_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    bid_ptr = bid_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    trick_ptr = trick_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print("Callbreak GPU PPO Self-Play Trainer")
    print("===================================")
    print(f"Device: {device} ({gpu_name}) | Envs/batch: {num_envs} | C-threads: {args.threads}")
    print(f"Init: {resumed_desc}")
    print(
        f"Session rounds: {args.rounds} (global {start_round + 1} -> {start_round + args.rounds}) "
        f"| Warmup: {warmup_rounds} | Epochs: {args.epochs} | MB: {args.minibatch} | Clip: {args.clip}"
    )

    steps_done = 0
    next_log = args.log_every
    next_ckpt = args.ckpt_every
    warmup_ckpt_done = warmup_rounds <= 0
    illegal_moves = 0
    nan_errors = 0

    win_wins = 0
    win_bids = 0.0
    win_tricks = 0.0
    win_scores = 0.0
    win_rewards = 0.0
    win_vloss = 0.0
    win_ent = 0.0
    win_clip = 0.0
    win_mbs = 0
    win_rounds = 0

    t0 = time.perf_counter()

    try:
        while steps_done < args.rounds:
            global_base = start_round + steps_done + 1
            lib.cb_vec_reset_all(vec_env, global_base)

            use_self_play = (steps_done >= warmup_rounds) and (len(pool_states) > 0)

            step_obs = []
            step_mask = []
            step_act = []
            step_prob = []
            step_val = []
            step_env_idx = []

            learner.eval()
            with torch.no_grad():
                if not use_self_play:
                    while True:
                        active_cnt = lib.cb_vec_prepare_learner_or_random(vec_env, obs_ptr, mask_ptr, done_ptr)
                        if active_cnt == 0:
                            break
                        active_mask = done_buf == 0
                        idx_np = np.nonzero(active_mask)[0]

                        obs_t = torch.from_numpy(obs_buf[idx_np]).to(device)
                        msk_t = torch.from_numpy(mask_buf[idx_np]).to(device)
                        probs_t, val_t = learner(obs_t, msk_t)

                        act_t = torch.multinomial(probs_t, 1).squeeze(-1)
                        prob_a_t = probs_t.gather(1, act_t.unsqueeze(-1)).squeeze(-1)

                        act_np = act_t.cpu().numpy().astype(np.int32)
                        act_buf.fill(0)
                        act_buf[idx_np] = act_np
                        ill = lib.cb_vec_step_actions(vec_env, act_ptr)
                        illegal_moves += ill

                        step_obs.append(obs_t)
                        step_mask.append(msk_t)
                        step_act.append(act_t)
                        step_prob.append(prob_a_t)
                        step_val.append(val_t)
                        step_env_idx.append(torch.from_numpy(idx_np).to(device))
                else:
                    opp_sd = random.choice(pool_states)
                    opp_net.load_state_dict(opp_sd)

                    while True:
                        active_cnt = lib.cb_vec_get_inputs(vec_env, obs_ptr, mask_ptr, seat_ptr)
                        if active_cnt == 0:
                            break

                        learner_idx = np.nonzero(seat_buf == 0)[0]
                        opp_idx = np.nonzero(seat_buf > 0)[0]

                        act_buf.fill(0)

                        if len(learner_idx) > 0:
                            obs_t = torch.from_numpy(obs_buf[learner_idx]).to(device)
                            msk_t = torch.from_numpy(mask_buf[learner_idx]).to(device)
                            probs_t, val_t = learner(obs_t, msk_t)
                            act_t = torch.multinomial(probs_t, 1).squeeze(-1)
                            prob_a_t = probs_t.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                            act_buf[learner_idx] = act_t.cpu().numpy().astype(np.int32)

                            step_obs.append(obs_t)
                            step_mask.append(msk_t)
                            step_act.append(act_t)
                            step_prob.append(prob_a_t)
                            step_val.append(val_t)
                            step_env_idx.append(torch.from_numpy(learner_idx).to(device))

                        if len(opp_idx) > 0:
                            opp_obs_t = torch.from_numpy(obs_buf[opp_idx]).to(device)
                            opp_msk_t = torch.from_numpy(mask_buf[opp_idx]).to(device)
                            opp_probs_t, _ = opp_net(opp_obs_t, opp_msk_t)
                            opp_act_t = torch.multinomial(opp_probs_t, 1).squeeze(-1)
                            act_buf[opp_idx] = opp_act_t.cpu().numpy().astype(np.int32)

                        ill = lib.cb_vec_step_actions(vec_env, act_ptr)
                        illegal_moves += ill

            if illegal_moves > 0:
                raise RuntimeError(f"Illegal moves detected: {illegal_moves}")

            lib.cb_vec_get_results(vec_env, rew_ptr, score_ptr, win_ptr, bid_ptr, trick_ptr)

            win_wins += int(win_buf.sum())
            win_bids += float(bid_buf.sum())
            win_tricks += float(trick_buf.sum())
            win_scores += float(score_buf.sum())
            win_rewards += float(rew_buf.sum())
            win_rounds += num_envs

            steps_done += num_envs
            global_round = start_round + steps_done

            # Assemble flat GPU batch tensors
            b_obs = torch.cat(step_obs, dim=0)
            b_mask = torch.cat(step_mask, dim=0)
            b_act = torch.cat(step_act, dim=0)
            b_old_prob = torch.cat(step_prob, dim=0)
            b_old_val = torch.cat(step_val, dim=0)
            b_eidx = torch.cat(step_env_idx, dim=0)

            rew_gpu = torch.from_numpy(rew_buf).to(device)
            b_ret = rew_gpu[b_eidx]
            b_adv = b_ret - b_old_val
            b_adv = (b_adv - b_adv.mean()) / b_adv.std().clamp_min(1e-6)

            progress = min(1.0, float(steps_done) / float(args.rounds))
            cur_lr = args.lr * (1.0 - 0.75 * progress)
            cur_ent = args.ent * (1.0 - 0.75 * progress)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            n_trans = b_obs.shape[0]
            learner.train()
            for _ in range(args.epochs):
                perm = torch.randperm(n_trans, device=device)
                for mb_s in range(0, n_trans, args.minibatch):
                    mb = perm[mb_s : mb_s + args.minibatch]
                    probs, val = learner(b_obs[mb], b_mask[mb])
                    p_a = probs.gather(1, b_act[mb].unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
                    old_p = b_old_prob[mb].clamp_min(1e-8)
                    ratio = p_a / old_p

                    adv_mb = b_adv[mb]
                    surr1 = ratio * adv_mb
                    surr2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv_mb
                    policy_loss = -torch.min(surr1, surr2).mean()

                    value_loss = F.mse_loss(val, b_ret[mb])

                    legal_probs = probs * b_mask[mb].float()
                    entropy = -(legal_probs * torch.log(legal_probs.clamp_min(1e-8))).sum(dim=-1).mean()

                    loss = policy_loss + args.vcoef * value_loss - cur_ent * entropy
                    if not torch.isfinite(loss):
                        nan_errors += 1
                        raise RuntimeError("NaN/Inf loss encountered")

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(learner.parameters(), 0.5)
                    optimizer.step()

                    clipped = ((ratio - 1.0).abs() > args.clip).float().mean().item()
                    win_vloss += float(value_loss.item())
                    win_ent += float(entropy.item())
                    win_clip += clipped
                    win_mbs += 1

            need_warmup_ckpt = (not warmup_ckpt_done) and (steps_done >= warmup_rounds)
            need_periodic_ckpt = (steps_done >= next_ckpt) or (steps_done >= args.rounds)
            if need_warmup_ckpt or need_periodic_ckpt:
                if need_warmup_ckpt:
                    warmup_ckpt_done = True
                while next_ckpt <= steps_done:
                    next_ckpt += args.ckpt_every

                if steps_done >= warmup_rounds:
                    sd_cpu = {k: v.detach().cpu().clone() for k, v in learner.state_dict().items()}
                    pool_states.append(sd_cpu)
                    if len(pool_states) > POOL_MAX:
                        pool_states.pop(0)

                save_cbnn(args.out, learner)
                torch.save(
                    {
                        "model": learner.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "total_rounds": global_round,
                        "pool": pool_states,
                    },
                    args.pt,
                )

            if steps_done >= next_log or steps_done >= args.rounds:
                while next_log <= steps_done:
                    next_log += args.log_every
                denom_r = max(1, win_rounds)
                denom_m = max(1, win_mbs)
                mode = "SelfPlay" if use_self_play else "vsRandom"
                print(
                    f"[Round {global_round:6d} | {mode:<8s}] "
                    f"WinRate: {100.0 * win_wins / denom_r:5.1f}% | "
                    f"AvgBid: {win_bids / denom_r:.2f} | AvgWon: {win_tricks / denom_r:.2f} | "
                    f"Score: {win_scores / denom_r:+5.2f} | R: {win_rewards / denom_r:+6.3f} | "
                    f"VLoss: {win_vloss / denom_m:.4f} | Ent: {win_ent / denom_m:.3f} | "
                    f"Clip: {100.0 * win_clip / denom_m:4.1f}%",
                    flush=True,
                )
                win_wins = 0
                win_bids = 0.0
                win_tricks = 0.0
                win_scores = 0.0
                win_rewards = 0.0
                win_vloss = 0.0
                win_ent = 0.0
                win_clip = 0.0
                win_mbs = 0
                win_rounds = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        final_global = start_round + steps_done
        print(
            f"\nTraining complete in {elapsed:.2f} s wall time ({steps_done / max(1e-6, elapsed):.1f} rounds/sec) "
            f"| Total rounds trained: {final_global}"
        )
        print(f"Saved: {args.out} (CBNN v1) and {args.pt} (GPU checkpoint)")
        print(f"Illegal moves: {illegal_moves} | NaN errors: {nan_errors}")
    finally:
        lib.cb_vec_destroy(vec_env)


if __name__ == "__main__":
    main()
