# LLM Engineering Lab

Bir müşteri sorusunun tokenlara ayrılmasını, embedding'e dönüşmesini ve ilgili belgeyle eşleşmesini izle. Deneyler örnek sipariş ve ürün bilgileri kullanır.

## Başlat

Bu bilgisayarda proje klasöründe PowerShell aç.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8092
```

[Deney ekranı](http://127.0.0.1:8092) · [FastAPI deneyleri](http://127.0.0.1:8092/docs)

Önce “Kaç günde elime ulaşır?” yaz. Ardından “Geri göndermek istiyorum” sorusuyla ilk sıradaki belgenin nasıl değiştiğine bak. Ekrandaki puan olasılık değildir. Bağlam örneği F42 siparişini ve son iki mesajı korur. Modelin gerçek bağlam sınırını ölçmez.

## Kodu hangi sırada okuyayım?

| Dosya | Görevi |
|---|---|
| [app/main.py](app/main.py) | HTTP isteklerini ilgili deneye yönlendirir |
| [app/search.py](app/search.py) | Metni tokenlara böler, ONNX ile embedding üretir ve benzerlik hesaplar |
| [app/context.py](app/context.py) | En yüksek puanlı belgeyi konuşmaya ekler |
| [app/postgres.py](app/postgres.py) | İsteğe bağlı pgvector araması yapar |
| [app/refunds.py](app/refunds.py) | SQLite kaydıyla tutarı doğrular, bir düzeltme hakkı verir |
| [app/evaluation.py](app/evaluation.py) | Yerel 100 soru ve canlı 8 soru deneylerini puanlar |
| [app/provider.py](app/provider.py) | Ücretli çağrıları ve kullanım kayıtlarını yönetir |

Yerel embedding modeli en fazla 128 model tokenı işler. Ekrandaki o200k_base ayrı bir tokenizer kullanır. DeepSeek için gerçek kullanım bilgisi API yanıtındaki usage alanındadır.

## Sıfırdan kurulum · Python 3.12

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_models.py
.\.venv\Scripts\python.exe -m pytest -q
```

Yeni kurulumda model dosyaları ve ilk kullanımda token sözlüğü internetten indirilir. Model dosyaları, sanal ortam, anahtarlar ve deney kayıtları Git dışında kalır.

## İsteğe bağlı PostgreSQL

Docker kuruluysa proje dizininde çalıştır.

```powershell
docker compose up -d
```

Yerel .env dosyasında DATABASE_URL=postgresql://postgres:local_lab@127.0.0.1:55432/postgres ayarla ve sunucuyu yeniden başlat. Deney geçici tablo kullanır. DATABASE_URL boşken sıralamayı NumPy yapar.

## Ücretli deneyler

Varsayılan olarak kapalıdır. Sadece yerel kullanım için .env dosyasında ENABLE_PAID_CALLS=1 ve DEEPSEEK_API_KEY tanımla. OpenAI deneyi ayrıca OPENAI_MODEL ve OPENAI_API_KEY ister. Sunucuyu yeniden başlat. Otomatik harcama limiti yoktur. Sunucuyu dış ağa açma.

| POST | İşlem |
|---|---|
| /rag | Seçilen kaynakla tek cevap |
| /refund | 800 TL öneriyi 600 TL bakiye ile karşılaştırır. force_failure=true ikinci hatayı simüle eder. Para göndermez. |
| /evaluate | İki modele sekizer soru. baseline=true ilk prompt'u kullanır. |
| /cache | Üç DeepSeek isteğinin kullanım sayaçları |
| /openai-cache | İki OpenAI isteğinin kullanım sayaçları |

results/ içindeki eski dosyalar Node.js deneylerine aittir. Yeni servis ücretli yanıtları results/python.jsonl dosyasına ekler. Kişisel veri kullanma. peakUSD önceki deneyin sabit örnek fiyatlarıyla tahmindir.


