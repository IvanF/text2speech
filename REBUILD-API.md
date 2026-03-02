# Пересборка API для обновления формы

После изменений в `services/api/static/index.html` нужно **пересобрать образ API**, иначе контейнер будет отдавать старую версию страницы.

```bash
docker compose build api
docker compose up -d
```

Или одной командой:

```bash
docker compose up -d --build api
```

После этого обновите страницу в браузере (лучше с принудительным обновлением: Ctrl+F5 или Cmd+Shift+R), чтобы сбросить кэш.
