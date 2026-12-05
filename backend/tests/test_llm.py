"""LLM layer tests. No downloads: the real Transformers pipeline is exercised with a tiny random model built locally."""
import pytest

from app import config as C
from app import llm

FACTS = "Delhi has 50 on hand against a 7-day forecast of 290. Bengaluru holds 500, so 240 units can move."


@pytest.fixture(autouse=True)
def reset_llm(monkeypatch):
    monkeypatch.setattr(llm, "_state", {"pipe": None, "loading": False, "error": None})
    monkeypatch.setattr(C, "LLM_PROVIDER", "transformers")


def test_numbers_must_come_from_the_facts():
    assert llm.numbers_grounded("Move 240 units from Bengaluru to Delhi.", FACTS)
    assert llm.numbers_grounded("Delhi needs 1,000 units", "Delhi needs 1000 units")
    assert not llm.numbers_grounded("Move 300 units from Bengaluru.", FACTS)       # invented quantity
    assert not llm.numbers_grounded("This saves Rs 12.5 per unit.", FACTS)          # invented figure


def test_off_by_default_returns_none(monkeypatch):
    monkeypatch.setattr(C, "LLM_PROVIDER", "none")
    assert llm.explain("why?", FACTS) is None


def test_not_ready_model_falls_back_without_blocking(monkeypatch):
    started = []
    monkeypatch.setattr(llm, "warm_up", lambda block=False: started.append(1))
    assert llm.explain("why?", FACTS) is None and started       # kicks off loading, caller uses rule-based text


def test_good_answer_is_used_and_hallucinated_answer_is_rejected(monkeypatch):
    monkeypatch.setitem(llm._state, "pipe", object())
    monkeypatch.setattr(llm, "_generate", lambda q, f: "Delhi is short, so move 240 units from Bengaluru.")
    assert llm.explain("why?", FACTS).endswith("Bengaluru.")
    monkeypatch.setattr(llm, "_generate", lambda q, f: "Move 999 units from Bengaluru.")
    assert llm.explain("why?", FACTS) is None
    monkeypatch.setattr(llm, "_generate", lambda q, f: (_ for _ in ()).throw(RuntimeError("oom")))
    assert llm.explain("why?", FACTS) is None


def test_load_failure_is_recorded_not_raised(monkeypatch):
    monkeypatch.setattr(C, "LLM_MODEL", "no/such-model-anywhere")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    llm.warm_up(block=True)
    s = llm.status()
    assert not s["ready"] and not s["loading"] and s["error"]
    assert llm.explain("why?", FACTS) is None


def test_real_transformers_pipeline_with_tiny_local_model(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    words = ["<pad>", "<unk>", "<s>", "</s>", "system", "user", "assistant", "Delhi", "Bengaluru", "move", "units", "240", "."]
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    fast.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}assistant"
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(words), n_layer=1, n_head=2, n_embd=16, n_positions=256,
                                       bos_token_id=2, eos_token_id=3, pad_token_id=0))
    model.save_pretrained(tmp_path)
    fast.save_pretrained(tmp_path)

    monkeypatch.setattr(C, "LLM_MODEL", str(tmp_path))
    llm.warm_up(block=True)
    assert llm.status()["ready"], llm.status()
    text = llm._generate("why?", "Delhi 240 units")       # the real pipeline(...) call with chat messages
    assert isinstance(text, str)
