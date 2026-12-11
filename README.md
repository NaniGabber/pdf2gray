# pdf2gray

Конвертує PDF у чорно-білий документ, обробляючи кожну сторінку адаптивним порогом OpenCV.

## Встановлення

Потрібен Python 3.10 або новіший:

```bash
python -m pip install -e ".[test]"
```

## Використання

```bash
pdf2gray "VW Passat B5 GP - 2009.pdf"
```

За замовчуванням буде створено файл із суфіксом `_bw.pdf`. Можна вказати вихідний файл:

```bash
pdf2gray input.pdf --output output.pdf
```

Або через модуль:

```bash
python main.py input.pdf -o output.pdf
```

Додаткові параметри:

```bash
pdf2gray input.pdf \
  --output output.pdf \
  --scale 2.0 \
  --block-size 11 \
  --c 5 \
  --clahe 2.0
```

- `--scale` — масштаб рендеру сторінки.
- `--block-size` — непарний розмір вікна адаптивного порогу.
- `--c` — константа адаптивного порогу.
- `--clahe` — сила контрастування CLAHE.
- `--test PAGE` — обробити лише сторінку з указаним номером, починаючи з 1.

## Тестування

```bash
python -m pytest
```
