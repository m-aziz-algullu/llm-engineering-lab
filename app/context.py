import json

from .search import search, tokens


def build_context(question):
    history = ["Siparişim F42. Kahverengi kılıf aldım."]
    for i in range(20):
        history.append(f"Mesaj {i} Yeni renkleri ve kampanyaları da merak ediyorum.")
    history.extend(["Kahverengi olanı soruyorum.", question])
    matches = search(question)
    # Eğitim senaryosunda sipariş sabit. Sadece son iki mesajı taşıyoruz.
    context = {
        "memory": {"id": "F42", "product": "kahverengi kılıf"},
        "source": matches[0]["body"],
        "recent": history[-2:],
    }
    prompt = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    return {
        "before": tokens("\n".join(history))["count"],
        "after": tokens(prompt)["count"],
        "matches": matches,
        "context": context,
    }
