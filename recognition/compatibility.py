"""Optional compatibility patches adapted from the supplied Kaggle notebook."""
from pathlib import Path
import importlib
import re

PETREL_PATCH_MARKER = "# KAGGLE_LOCAL_RAWFRAME_PATCH: make petrel_client optional"

def patch_optional_petrel_import(repo_dir: Path) -> Path:
    loading_path = Path(repo_dir) / "mmaction" / "datasets" / "transforms" / "loading.py"
    if not loading_path.is_file():
        raise FileNotFoundError(
            "Could not locate the bundled MMAction2 loading module: "
            f"{loading_path}"
        )

    source = loading_path.read_text(encoding="utf-8")
    if PETREL_PATCH_MARKER in source:
        print("Petrel compatibility patch already present:", loading_path)
        return loading_path

    target = "from petrel_client import client"
    if target not in source:
        if "petrel_client" not in source:
            print("No petrel_client import is present; no patch is needed:", loading_path)
            return loading_path
        raise RuntimeError(
            "Found an unfamiliar petrel_client import layout in "
            f"{loading_path}. Refusing a blind source edit."
        )

    replacement = """# KAGGLE_LOCAL_RAWFRAME_PATCH: make petrel_client optional
try:
    from petrel_client import client
except ImportError:
    class _UnavailablePetrelClientModule:
        class Client:
            def __init__(self, *args, **kwargs):
                self._error_message = (
                    "petrel_client is unavailable. This notebook supports the "
                    "local RawframeDataset path only; configure/install the "
                    "real Petrel SDK before using remote object storage."
                )

            def __getattr__(self, name):
                raise RuntimeError(self._error_message)

    client = _UnavailablePetrelClientModule()
"""

    patched = source.replace(target, replacement, 1)
    compile(patched, str(loading_path), "exec")

    backup_path = loading_path.with_name(loading_path.name + ".before_optional_petrel_patch")
    if not backup_path.exists():
        backup_path.write_text(source, encoding="utf-8")

    loading_path.write_text(patched, encoding="utf-8")
    importlib.invalidate_caches()
    print("Patched optional petrel_client import:", loading_path)
    return loading_path
STDHA_PATCH_MARKER = "# KAGGLE_PYTORCH_SDPA_COMPAT_PATCH"

def patch_stdha_for_modern_pytorch(stdha_path: Path) -> Path:
    if not stdha_path.is_file():
        raise FileNotFoundError(f"Could not find ZeroI2V STDHA source: {stdha_path}")

    source = stdha_path.read_text(encoding="utf-8")
    if STDHA_PATCH_MARKER in source:
        print("STDHA PyTorch compatibility patch already present:", stdha_path)
        return stdha_path

    # Match the old call and preserve its indentation.
    pattern = re.compile(
        r'(?P<indent>^[ \t]*)'
        r'attn_output,\s*attn_output_weights\s*=\s*'
        r'F\._scaled_dot_product_attention\('
        r'q,\s*k,\s*v,\s*attn_mask,\s*dropout_p\)',
        re.MULTILINE,
    )
    match = pattern.search(source)

    if match is None:
        if "F._scaled_dot_product_attention" not in source:
            print("No old private SDPA call remains; no patch is needed:", stdha_path)
            return stdha_path
        raise RuntimeError(
            "Found an unfamiliar _scaled_dot_product_attention layout in "
            f"{stdha_path}. Refusing a blind source edit."
        )

    indent = match.group("indent")
    child = indent + "    "
    grand = child + "    "
    great = grand + "    "

    replacement_lines = [
        indent + STDHA_PATCH_MARKER,
        indent + "if need_weights:",
        child + "# Manual compatibility path for callers requesting weights.",
        child + "scale_factor = q.size(-1) ** -0.5",
        child + "attn_output_weights = torch.bmm(q, k.transpose(-2, -1)) * scale_factor",
        child + "if attn_mask is not None:",
        grand + "if attn_mask.dtype == torch.bool:",
        great + "attn_output_weights = attn_output_weights.masked_fill(attn_mask, float('-inf'))",
        grand + "else:",
        great + "attn_output_weights = attn_output_weights + attn_mask",
        child + "attn_output_weights = F.softmax(attn_output_weights, dim=-1)",
        child + "if dropout_p > 0.0:",
        grand + "attn_output_weights = F.dropout(attn_output_weights, p=dropout_p, training=True)",
        child + "attn_output = torch.bmm(attn_output_weights, v)",
        indent + "else:",
        child + "# Public PyTorch SDPA returns only the attention output.",
        child + "sdpa_mask = attn_mask",
        child + "if sdpa_mask is not None and sdpa_mask.dtype == torch.bool:",
        grand + "# Public SDPA uses True=allowed; old MHA bool masks use True=blocked.",
        grand + "sdpa_mask = ~sdpa_mask",
        child + "attn_output = F.scaled_dot_product_attention(",
        grand + "q,",
        grand + "k,",
        grand + "v,",
        grand + "attn_mask=sdpa_mask,",
        grand + "dropout_p=dropout_p,",
        child + ")",
        child + "attn_output_weights = None",
    ]
    replacement = "\n".join(replacement_lines)

    patched = pattern.sub(replacement, source, count=1)
    compile(patched, str(stdha_path), "exec")

    backup_path = stdha_path.with_name(stdha_path.name + ".before_pytorch_sdpa_patch")
    if not backup_path.exists():
        backup_path.write_text(source, encoding="utf-8")

    stdha_path.write_text(patched, encoding="utf-8")
    importlib.invalidate_caches()
    print("Patched modern PyTorch SDPA compatibility:", stdha_path)
    return stdha_path

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path)
    a=p.parse_args()
    patch_optional_petrel_import(a.repo)
    patch_stdha_for_modern_pytorch(a.repo / "mmaction/models/common/stdha.py")
