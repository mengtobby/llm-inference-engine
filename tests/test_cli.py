import json

import pytest
from hf_oracle import make_tiny_hf_checkpoint
from tokenizers import Tokenizer as RawTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from minivllm.generate import main, new_text


@pytest.fixture
def tiny_dir(tmp_path, monkeypatch):
    make_tiny_hf_checkpoint(tmp_path, 4)
    words = ["[UNK]", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "hello"]
    vocab = {word: i for i, word in enumerate(words + [f"token{i}" for i in range(251)])}
    tokenizer = RawTokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": 3}))
    monkeypatch.setenv("MINIVLLM_MODEL_DIR", str(tmp_path))
    return tmp_path


def test_cli(tiny_dir, capsys):
    args = ["hello", "--raw", "--seed", "0", "--temperature", "0", "--max-new-tokens", "2"]
    assert main(args) == 0
    cached = capsys.readouterr()
    assert cached.out
    assert "Prompt tokens:" in cached.err and "Cache: yes" in cached.err
    assert main([*args, "--no-cache"]) == 0
    uncached = capsys.readouterr()
    assert uncached.out == cached.out
    assert "Cache: no" in uncached.err
    assert main(["hello", "--max-new-tokens", "1"]) == 0


def test_new_text_holds_incomplete():
    class Fake:
        def decode(self, ids):
            return {1: "hello", 2: "hello\ufffd", 3: "hello🙂"}[len(ids)]

    fake = Fake()
    assert new_text(fake, [1], "") == "hello"
    assert new_text(fake, [1, 2], "hello") == ""
    assert new_text(fake, [1, 2, 3], "hello") == "🙂"
