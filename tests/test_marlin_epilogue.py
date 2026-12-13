"""CPU address-map regression for W4A16O16; requires pytest and g++ only.

Run: python -m pytest -q tests/test_marlin_epilogue.py
This compiles the header's actual address setup, not the CUDA kernel. Coordinate
agreement does not validate GEMM arithmetic, synchronization, or GPU execution.
"""
from pathlib import Path
import re
import subprocess

import pytest


HEADER = Path(__file__).resolve().parents[1] / "csrc/linear/marlin_gemm_kernel.cuh"


@pytest.fixture(scope="session")
def address_maps(tmp_path_factory):
    source = HEADER.read_text()
    match = re.search(
        r"auto write_result = \[&\] \(\) \{(.*?)"
        r"// We first reorder in shared memory", source, re.S
    )
    assert match, "Could not locate write_result address setup"
    # Both output branches, including shared/global offsets and deltas, come
    # directly from the header. There are no CUDA calls in this source slice.
    setup = match.group(1)
    code = r'''
#include <algorithm>
#include <iostream>
#include <string>

template<int thread_n_blocks>
void addresses(int prob_m, int tot_m, int slice_col, bool output_transpose) {
  constexpr int threads = 256;
  const int prob_n = 2 * (16 * thread_n_blocks);
  const int thread_m_blocks = (prob_m + 15) / 16;
  for (int tid = 0; tid < threads; ++tid) {
    struct { int x; } threadIdx{tid};
    ADDRESS_SETUP
    const int rows_per_step = threads / (2 * thread_n_blocks);
    const int steps = (16 * thread_m_blocks + rows_per_step - 1) / rows_per_step;
    for (int i = 0; i < steps; ++i) {
      if (d_gl_wr < d_gl_wr_end) {
        if (output_transpose) {
          // Same vector/scalar store coverage, expressed in half elements.
          for (int j = 0; j < std::min(8, d_gl_wr_end_m - d_gl_wr); ++j)
            std::cout << d_gl_wr + j << ' '
                      << d_sh_rd + j * d_sh_stride * 8 << '\n';
        } else {
          for (int j = 0; j < 8; ++j)
            std::cout << d_gl_wr * 8 + j << ' ' << d_sh_rd * 8 + j << '\n';
        }
        d_gl_wr += d_gl_wr_delta;
        d_sh_rd += d_sh_rd_delta;
      }
    }
  }
}
int main(int argc, char** argv) {
  const int nblocks = std::stoi(argv[1]);
  const int rows = std::stoi(argv[2]), stride = std::stoi(argv[3]);
  const int slice = std::stoi(argv[4]), transpose = std::stoi(argv[5]);
  if (nblocks == 8) addresses<8>(rows, stride, slice, transpose);
  else if (nblocks == 16) addresses<16>(rows, stride, slice, transpose);
  else return 1;
}
'''.replace("ADDRESS_SETUP", setup)
    directory = tmp_path_factory.mktemp("marlin-addresses")
    cpp, executable = directory / "addresses.cpp", directory / "addresses"
    cpp.write_text(code)
    subprocess.run(["g++", "-std=c++11", "-O2", str(cpp), "-o", str(executable)], check=True)

    def evaluate(nblocks, rows, stride, column_slice, transpose):
        output = subprocess.check_output(
            [str(executable), *map(str, (nblocks, rows, stride, column_slice, int(transpose)))],
            text=True,
        )
        return [tuple(map(int, line.split())) for line in output.splitlines()]

    return evaluate


@pytest.mark.parametrize("nblocks", [8, 16])
@pytest.mark.parametrize("rows", [8, 16, 24, 32, 40, 48, 56, 64])
@pytest.mark.parametrize("extra_stride", [0, 64])
def test_transposed_epilogue_matches_row_major(address_maps, nblocks, rows, extra_stride):
    """Cover both dispatched widths, 1-4 M blocks, and a larger total-M pitch.

    The public transposed binding pads M to eight rows. Coordinate tags are
    assigned by inverting the unchanged row-major store, independently of the
    transposed formula being fixed. Both column slices must cover every output
    once, without reading padding outside that row-major shared-memory map.
    """
    width = 16 * nblocks
    columns = 2 * width
    stride = rows + extra_stride
    for column_slice in (0, 1):
        row_major = address_maps(nblocks, rows, stride, column_slice, False)
        shared_tags = {shared: divmod(global_, columns) for global_, shared in row_major}
        expected = {(row, col) for row in range(rows)
                    for col in range(column_slice * width, (column_slice + 1) * width)}
        assert len(row_major) == len(shared_tags) == len(expected)
        assert set(shared_tags.values()) == expected

        transposed = address_maps(nblocks, rows, stride, column_slice, True)
        destinations = [(global_ % stride, global_ // stride) for global_, _ in transposed]
        assert len(destinations) == len(set(destinations)) == len(expected)
        assert set(destinations) == expected
        mismatches = [(destination, shared_tags.get(shared))
                      for destination, (_, shared) in zip(destinations, transposed)
                      if shared_tags.get(shared) != destination]
        assert not mismatches, (len(mismatches), mismatches[:4])
