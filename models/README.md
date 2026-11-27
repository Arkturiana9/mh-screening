# Папка для модели (в git не хранится)

Положите сюда содержимое deploy_v3.zip:

- model.onnx — ruBert-base fold 2, fp32, около 680 МБ
- tokenizer.json (может лежать во вложенной папке tokenizer/)
- meta.json, threshold_v3.json — порог 0.9259 и номер фолда

Ссылка на архив: https://drive.google.com/file/d/1n33DcmIMnbalgL-68cESZ0ge0aztOGfO/view?usp=sharing

Сервис ищет файлы рекурсивно, поэтому вложенные папки допустимы.
