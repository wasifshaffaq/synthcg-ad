"""
Streaming O(1) Dual-Subspace Feature Extractor for Encrypted Cloud Gaming PCAPs.

Reads standard libpcap (.pcap) files packet-by-packet without buffering payloads,
partitioning time into non-overlapping 100 ms windows (Delta W = 0.1 s) and
emitting the 14-dimensional feature schema (f1..f14) across:
  - Volumetric & Transport subspace (x_vol in R^8): f1..f8
  - Cross-Flow Coupling subspace    (x_cpl in R^6): f9..f14

Port mapping for native NVIDIA GeForce NOW sessions (Lyu & Sivaraman, ToN 2025):
  - UDP 49003: Downstream RTP/UDP video
  - UDP 49004 / 49005: Upstream / downstream audio
  - UDP 49006: Upstream player control inputs
  - TCP 322 / 49100: Management & signaling
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import struct
from typing import Iterator, Tuple

FEATURE_NAMES = [
    "f1_video_pps",
    "f2_video_mbps",
    "f3_video_pkt_bytes",
    "f4_video_iat_ms",
    "f5_video_iat_std_ms",
    "f6_audio_pps",
    "f7_tcp_mgmt_pps",
    "f8_syn_flow_ratio",
    "f9_input_pps",
    "f10_input_iat_ms",
    "f11_input_iat_std_ms",
    "f12_input_video_ratio",
    "f13_input_video_xcorr",
    "f14_mgmt_media_ratio",
]

WINDOW_SEC = 0.100  # 100 ms non-overlapping windows
N_BINS = 10         # 10 ms sub-window bins (20 ints = 80 bytes per session)


class WindowState:
    """Strictly O(1)-space state accumulator for one 100 ms window."""

    __slots__ = (
        "vid_cnt", "vid_bytes", "vid_last_ts", "vid_iat_sum", "vid_iat_sq", "vid_iat_n",
        "aud_cnt",
        "mgmt_cnt", "tcp_syn_cnt", "tcp_pkt_cnt", "flow_hashes",
        "in_cnt", "in_last_ts", "in_iat_sum", "in_iat_sq", "in_iat_n",
        "bins_in", "bins_vid",
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.vid_cnt = 0
        self.vid_bytes = 0
        self.vid_last_ts = -1.0
        self.vid_iat_sum = 0.0
        self.vid_iat_sq = 0.0
        self.vid_iat_n = 0

        self.aud_cnt = 0
        self.mgmt_cnt = 0
        self.tcp_syn_cnt = 0
        self.tcp_pkt_cnt = 0
        self.flow_hashes = set()

        self.in_cnt = 0
        self.in_last_ts = -1.0
        self.in_iat_sum = 0.0
        self.in_iat_sq = 0.0
        self.in_iat_n = 0

        self.bins_in = [0] * N_BINS
        self.bins_vid = [0] * N_BINS

    def update(
        self,
        ts: float,
        win_start: float,
        proto: int,
        sport: int,
        dport: int,
        pkt_len: int,
        tcp_flags: int,
        flow_key: Tuple[int, int, int, int, int],
    ) -> None:
        b = int((ts - win_start) / (WINDOW_SEC / N_BINS))
        if b < 0:
            b = 0
        elif b >= N_BINS:
            b = N_BINS - 1

        self.flow_hashes.add(flow_key)

        if proto == 17:  # UDP
            if dport == 49003 or (sport == 49003 and pkt_len > 200):
                self.vid_cnt += 1
                self.vid_bytes += pkt_len
                self.bins_vid[b] += 1
                if self.vid_last_ts >= 0.0:
                    dt_ms = (ts - self.vid_last_ts) * 1000.0
                    self.vid_iat_sum += dt_ms
                    self.vid_iat_sq += dt_ms * dt_ms
                    self.vid_iat_n += 1
                self.vid_last_ts = ts
            elif sport in (49004, 49005) or dport in (49004, 49005):
                self.aud_cnt += 1
            elif sport == 49006 or dport == 49006:
                self.in_cnt += 1
                self.bins_in[b] += 1
                if self.in_last_ts >= 0.0:
                    dt_ms = (ts - self.in_last_ts) * 1000.0
                    self.in_iat_sum += dt_ms
                    self.in_iat_sq += dt_ms * dt_ms
                    self.in_iat_n += 1
                self.in_last_ts = ts
        elif proto == 6:  # TCP
            self.tcp_pkt_cnt += 1
            if (tcp_flags & 0x02) and not (tcp_flags & 0x10):
                self.tcp_syn_cnt += 1
            if sport in (322, 49100) or dport in (322, 49100):
                self.mgmt_cnt += 1

    def finalize(self) -> list[float]:
        scale = 1.0 / WINDOW_SEC  # 10.0 for 100 ms windows
        f1 = self.vid_cnt * scale
        f2 = (self.vid_bytes * 8.0 * scale) / 1e6
        f3 = (self.vid_bytes / self.vid_cnt) if self.vid_cnt > 0 else 0.0

        if self.vid_iat_n > 0:
            f4 = self.vid_iat_sum / self.vid_iat_n
            var_v = max(0.0, (self.vid_iat_sq / self.vid_iat_n) - f4 * f4)
            f5 = math.sqrt(var_v)
        else:
            f4 = 100.0
            f5 = 0.0

        f6 = self.aud_cnt * scale
        f7 = self.mgmt_cnt * scale
        tot_pkts = max(1, self.vid_cnt + self.aud_cnt + self.in_cnt + self.tcp_pkt_cnt)
        f8 = (self.tcp_syn_cnt + max(0, len(self.flow_hashes) - 4)) / tot_pkts

        f9 = self.in_cnt * scale
        if self.in_iat_n > 0:
            f10 = self.in_iat_sum / self.in_iat_n
            var_i = max(0.0, (self.in_iat_sq / self.in_iat_n) - f10 * f10)
            f11 = math.sqrt(var_i)
        else:
            f10 = 100.0
            f11 = 0.0

        f12 = f9 / max(f1, 1.0)

        # Eq. (2): 10-bin Pearson burst cross-correlation
        mean_in = sum(self.bins_in) / N_BINS
        mean_vid = sum(self.bins_vid) / N_BINS
        num = sum((ci - mean_in) * (cv - mean_vid) for ci, cv in zip(self.bins_in, self.bins_vid))
        den_in = sum((ci - mean_in) ** 2 for ci in self.bins_in)
        den_vid = sum((cv - mean_vid) ** 2 for cv in self.bins_vid)
        f13 = num / (math.sqrt(den_in + 1e-9) * math.sqrt(den_vid + 1e-9))

        f14 = f7 / max(f1 + f6 + f9, 1.0)
        return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14]


def iter_pcap_packets(pcap_path: str, max_packets: int = 0) -> Iterator[Tuple[float, int, int, int, int, int, Tuple[int, int, int, int, int]]]:
    """Stream IPv4/TCP/UDP metadata from a standard libpcap file."""
    with open(pcap_path, "rb") as f:
        ghdr = f.read(24)
        if len(ghdr) < 24:
            return
        magic = struct.unpack("<I", ghdr[:4])[0]
        if magic == 0xA1B2C3D4:
            endian, ts_div = "<", 1e6
        elif magic == 0xD4C3B2A1:
            endian, ts_div = ">", 1e6
        elif magic == 0xA1B23C4D:
            endian, ts_div = "<", 1e9
        else:
            raise ValueError(f"Unsupported pcap magic {hex(magic)} in {pcap_path}")

        _, _, _, _, _, _, linktype = struct.unpack(endian + "IHHIIII", ghdr)
        l2_off = 14 if linktype == 1 else (16 if linktype == 113 else 0)
        phdr_fmt = endian + "IIII"

        count = 0
        while True:
            phdr = f.read(16)
            if len(phdr) < 16:
                break
            ts_sec, ts_sub, incl_len, orig_len = struct.unpack(phdr_fmt, phdr)
            pkt = f.read(incl_len)
            if len(pkt) < incl_len:
                break
            count += 1
            if max_packets and count > max_packets:
                break

            if l2_off == 14 and len(pkt) >= 14:
                eth_type = struct.unpack("!H", pkt[12:14])[0]
                if eth_type != 0x0800:
                    continue
            ip_off = l2_off
            if len(pkt) < ip_off + 20:
                continue
            ver = pkt[ip_off] >> 4
            if ver != 4:
                continue
            ihl = (pkt[ip_off] & 0x0F) * 4
            proto = pkt[ip_off + 9]
            src_ip, dst_ip = struct.unpack("!II", pkt[ip_off + 12 : ip_off + 20])
            l4_off = ip_off + ihl
            if proto not in (6, 17) or len(pkt) < l4_off + 4:
                continue
            sport, dport = struct.unpack("!HH", pkt[l4_off : l4_off + 4])
            tcp_flags = pkt[l4_off + 13] if (proto == 6 and len(pkt) >= l4_off + 14) else 0
            ts = ts_sec + ts_sub / ts_div
            yield ts, proto, sport, dport, orig_len, tcp_flags, (src_ip, dst_ip, sport, dport, proto)


def extract_windows(pcap_path: str, condition: str, max_packets: int = 0) -> list[list]:
    """Convert a PCAP stream into 100 ms 14-dimensional feature windows."""
    rows = []
    state = WindowState()
    win_start = None
    src_name = os.path.basename(pcap_path)

    for ts, proto, sport, dport, pkt_len, tcp_flags, fkey in iter_pcap_packets(pcap_path, max_packets=max_packets):
        if win_start is None:
            win_start = ts
        while ts >= win_start + WINDOW_SEC:
            if state.vid_cnt > 0 or state.in_cnt > 0:
                rows.append(state.finalize() + [condition, src_name])
            state.reset()
            win_start += WINDOW_SEC
        state.update(ts, win_start, proto, sport, dport, pkt_len, tcp_flags, fkey)

    if state.vid_cnt > 0:
        rows.append(state.finalize() + [condition, src_name])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 14-dim 100 ms streaming features from LORIA PCAP.")
    parser.add_argument("--pcap", required=True, help="Path to .pcap file")
    parser.add_argument("--condition", default="real_clean", help="Condition label")
    parser.add_argument("--out", default="", help="Optional output CSV path")
    parser.add_argument("--max-packets", type=int, default=0, help="Optional cap on packets parsed (0 = full file)")
    args = parser.parse_args()

    rows = extract_windows(args.pcap, args.condition, max_packets=args.max_packets)
    print(f"Extracted {len(rows)} windows from {args.pcap}")
    if args.out and rows:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(FEATURE_NAMES + ["condition", "source_file"])
            writer.writerows(rows)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
