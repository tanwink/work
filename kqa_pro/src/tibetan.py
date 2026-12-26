from .llm import chat


def to_english(bo):
    txt = chat(
        "把下面的藏语问题翻译成英语，保留其中的专有名词原样，只输出英文译文：\n" + bo,
        system="只输出英文译文。",
        temperature=0.0,
        max_tokens=160,
    )
    return txt.strip()
