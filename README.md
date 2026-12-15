# Vision Inference API (FastAPI + YOLO)

Görüntü üzerinde nesne tespiti yapan, bunu **HTTP servisi** olarak sunan bir FastAPI uygulaması. Model yükleme, görsel doğrulama, JSON/annotated JPEG dönüşü ve gerçek zamanlı akışlar için base64 kare endpoint'i içerir.

Bu proje; bir görüntü işleme modelinin **gerçek bir sisteme nasıl entegre edildiğini** gösterir: tek seferlik script yerine sürdürülebilir, test edilebilir ve Docker ile taşınabilir bir servis.

## Özellikler

- `POST /detect` → görsel yükle, tespitleri **JSON** olarak al
- `POST /detect/annotated` → kutuları çizilmiş **JPEG** olarak al
- `POST /detect/frame` → base64 kare ile tespit (kamera/video akışı entegrasyonu)
- `GET /health` ve `GET /model/info` → servis ve model durumu
- Dosya türü ve boyut doğrulaması (415 / 413 / 400)
- Ortam değişkenleriyle yapılandırma (`VISION_*`)
- CORS desteği
- Docker + docker-compose
- Testlerde modeli sahte (fake) servisle değiştirerek hızlı ve bağımsız test

## Demo

Servis `bus.jpg` üzerinde çalıştırıldığında dönen gerçek yanıt (`POST /detect`):

```json
{"width": 810, "height": 1080, "count": 4, "detections": [ {"class_name": "bus", "confidence": 0.8733}, {"class_name": "person", "confidence": 0.8657}, {"class_name": "person", "confidence": 0.8527}, {"class_name": "person", "confidence": 0.8253} ]}
```

Tam yanıt: [`demo/detect_response.json`](demo/detect_response.json)

`POST /detect/annotated` çıktısı ([`demo/annotated_bus.jpg`](demo/annotated_bus.jpg), 351 KB JPEG):

![Annotated çıktı](demo/annotated_bus.jpg)

Aynı sonucu kendiniz üretmek için:

```bash
uvicorn app.main:app --port 8000

curl -X POST http://localhost:8000/detect -F "file=@bus.jpg" -o demo/detect_response.json
curl -X POST http://localhost:8000/detect/annotated -F "file=@bus.jpg" -o demo/annotated_bus.jpg
```

## Kurulum

```bash
git clone https://github.com/AhadEmirKOC/fastapi-vision-service.git
cd fastapi-vision-service

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

Çalıştırma:

```bash
uvicorn app.main:app --reload --port 8000
```

Swagger arayüzü: http://localhost:8000/docs

## Yapılandırma

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `VISION_MODEL_PATH` | `yolov8n.pt` | Model ağırlığı veya yolu |
| `VISION_CONF` | `0.35` | Güven eşiği |
| `VISION_IOU` | `0.5` | NMS IoU eşiği |
| `VISION_IMGSZ` | `640` | Çıkarım çözünürlüğü |
| `VISION_DEVICE` | otomatik | `cpu`, `cuda:0`... |
| `VISION_MAX_UPLOAD_MB` | `10` | Maksimum yükleme boyutu |
| `VISION_CORS_ORIGINS` | `*` | Virgülle ayrılmış origin listesi |

`.env` dosyası da okunur.

## Kullanım

**Sağlık kontrolü:**

```bash
curl http://localhost:8000/health
```

**Görsel üzerinde tespit:**

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@ornek.jpg"
```

Örnek yanıt:

```json
{
  "width": 1280,
  "height": 720,
  "count": 2,
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.91,
      "bbox": [312.0, 88.0, 402.0, 420.0]
    }
  ]
}
```

**Kutuları çizilmiş görsel:**

```bash
curl -X POST http://localhost:8000/detect/annotated \
  -F "file=@ornek.jpg" --output sonuc.jpg
```

**Base64 kare (gerçek zamanlı akış):**

```bash
curl -X POST http://localhost:8000/detect/frame \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "<base64-veri>"}'
```

## Docker

```bash
docker compose up --build
```

Model dosyasını `models/` klasörüne koyup `VISION_MODEL_PATH=/models/yolov8n.pt` verirseniz imajı yeniden oluşturmadan model değiştirebilirsiniz.

```yaml
services:
  vision-api:
    environment:
      VISION_MODEL_PATH: /models/yolov8n.pt
    volumes:
      - ./models:/models
```

## Proje yapısı

```
.
├── app/
│   ├── main.py          # FastAPI uygulaması ve endpoint'ler
│   ├── detector.py      # model yükleme + tespit + çizim
│   ├── schemas.py       # Pydantic istek/yanıt modelleri
│   └── settings.py      # ortam değişkenleri
├── tests/
│   └── test_api.py
├── demo/                # README'de gösterilen gerçek API çıktıları
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Testler

```bash
pip install -r requirements-dev.txt
pytest -q
```

Testler modeli indirmez; `get_service` bağımlılığı sahte servisle değiştirilir. Böylece CI ortamında saniyeler içinde çalışır.

## Tasarım notları

- Model **tembel (lazy)** yüklenir; ilk istekte yüklenir, sonraki isteklerde yeniden kullanılır.
- Çıkarım `threading.Lock` ile serileştirilir; Ultralytics oturumları eşzamanlı çağrıda güvenli değildir.
- Yükleme boyutu ve MIME türü endpoint seviyesinde doğrulanır.
- Yanıtlar Pydantic modelleriyle doğrulanır; OpenAPI şeması otomatik üretilir.

## Yol haritası

- [ ] Batch endpoint (`/detect/batch`)
- [ ] Model sıcak yeniden yükleme (`/admin/reload`)
- [ ] Prometheus metrikleri
- [ ] API anahtarı / rate limiting

## Lisans

MIT © 2026 Ahad Emir Koç
