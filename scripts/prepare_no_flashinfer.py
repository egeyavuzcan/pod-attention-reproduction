"""Creates copies of the authors' test scripts that run without FlashInfer.

Usage: python prepare_no_flashinfer.py /content/vattention/pod_attn
The authors' files are not modified. FlashInfer columns are written as 0 in the output.
"""
import os
import sys

STUB = '''class fibench:  # FlashInfer is not installed; its columns are written as 0
    do_flashinfer_prefill_paged = staticmethod(lambda *a, **k: (None, 0))
    do_flashinfer_prefill_input = staticmethod(lambda *a, **k: (None, 0))
    do_flashinfer_decode_paged = staticmethod(lambda *a, **k: 0)
    do_flashinfer_fused_paged = staticmethod(lambda *a, **k: 0)
    do_flashinfer_pod = staticmethod(lambda *a, **k: (None, None, 0))
'''
tests = os.path.join(sys.argv[1], "tests")


def copy(src, dst, *changes):
    text = open(os.path.join(tests, src)).read()
    for old, new in changes:
        if old not in text:
            sys.exit(f"{src}: expected text not found: {old!r}")
        text = text.replace(old, new)
    open(os.path.join(tests, dst), "w").write(text)


stub = ("import fibench\n", STUB)
copy("chunked_quantization.py", "fig6_nofi.py", stub)
copy("attn_sweep.py", "fig11_nofi.py", stub)
copy("banner_fig_profile.py", "fig1_profile_nofi.py", stub)
# Colab runs as root, so "sudo" is not needed for the profiler
copy("banner_fig.sh", "fig1_nofi.sh", ("sudo ", ""), ("banner_fig_profile.py", "fig1_profile_nofi.py"))
copy("tile_sizes.sh", "fig10_nosudo.sh", ("sudo ", ""))
