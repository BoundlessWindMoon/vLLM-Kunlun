"""Correctness fallbacks for DeepSeek V4 packed KV cache operations."""

import torch


_TOKEN_FP8_DIM = 448
_TOKEN_BF16_DIM = 64
_TOKEN_SCALE_DIM = 8
_QUANT_BLOCK_SIZE = 64
_TOKEN_DATA_SIZE = _TOKEN_FP8_DIM + _TOKEN_BF16_DIM * 2
_NUM_QUANT_BLOCKS = _TOKEN_FP8_DIM // _QUANT_BLOCK_SIZE


def _decode_e4m3(raw: torch.Tensor, use_fnuz: bool) -> torch.Tensor:
    bits = raw.to(torch.int32)
    sign = 1.0 - 2.0 * ((bits >> 7) & 1).float()
    exponent = ((bits >> 3) & 0xF).float()
    mantissa = (bits & 0x7).float()

    if use_fnuz:
        magnitude = torch.where(
            exponent == 0,
            mantissa * (2.0**-10),
            torch.pow(2.0, exponent - 8.0) * (1.0 + mantissa / 8.0),
        )
        decoded = sign * magnitude
        return torch.where(bits == 0x80, torch.nan, decoded)

    magnitude = torch.where(
        exponent == 0,
        mantissa * (2.0**-9),
        torch.pow(2.0, exponent - 7.0) * (1.0 + mantissa / 8.0),
    )
    decoded = sign * magnitude
    return torch.where((bits & 0x7F) == 0x7F, torch.nan, decoded)


def dequantize_and_gather_k_cache_pytorch(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
    use_fnuz: bool = False,
) -> None:
    """Gather V4 pages whose token data and scales occupy separate regions."""
    num_reqs = seq_lens.shape[0]

    for batch_idx in range(num_reqs):
        seq_len = int(seq_lens[batch_idx].item())
        gather_len = (
            int(gather_lens[batch_idx].item())
            if gather_lens is not None
            else seq_len
        )
        start_pos = seq_len - gather_len

        for gather_idx in range(gather_len):
            position = start_pos + gather_idx
            logical_block = position // block_size
            position_in_block = position % block_size
            physical_block = int(block_table[batch_idx, logical_block].item())

            # BF16 caches use a plain row written by the compressor fallback.
            # Only uint8 caches use the packed 448 FP8 + 64 BF16 layout below.
            if k_cache.dtype != torch.uint8:
                output_row = out[batch_idx, offset + gather_idx]
                token = k_cache[physical_block, position_in_block].reshape(-1)
                output_row.copy_(token[: output_row.shape[-1]].to(out.dtype))
                continue

            block_bytes = k_cache[physical_block].reshape(-1).view(torch.uint8)
            data_offset = position_in_block * _TOKEN_DATA_SIZE
            scale_offset = (
                block_size * _TOKEN_DATA_SIZE
                + position_in_block * _TOKEN_SCALE_DIM
            )

            token_bytes = block_bytes[data_offset : data_offset + _TOKEN_DATA_SIZE]
            fp8_bytes = token_bytes[:_TOKEN_FP8_DIM]
            bf16_values = token_bytes[_TOKEN_FP8_DIM:].view(torch.bfloat16)
            scale_bytes = block_bytes[
                scale_offset : scale_offset + _NUM_QUANT_BLOCKS
            ]

            fp8_values = _decode_e4m3(fp8_bytes, use_fnuz)
            scales = torch.pow(2.0, scale_bytes.float() - 127.0).repeat_interleave(
                _QUANT_BLOCK_SIZE
            )
            output_row = out[batch_idx, offset + gather_idx]
            output_row[:_TOKEN_FP8_DIM] = (fp8_values * scales).to(out.dtype)
            output_row[_TOKEN_FP8_DIM:] = bf16_values
