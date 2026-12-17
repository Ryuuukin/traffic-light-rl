# Как задеплоить на Streamlit Community Cloud (≈10 минут)

## 1. Распаковать архив
Внутри папка `traffic-light-rl-streamlit`. В ней должны быть:
`streamlit_app.py`, `requirements.txt`, `README.md`, папка `assets` и скрытая папка `.streamlit`.

На Mac скрытые папки не видны: в Finder нажмите **Cmd + Shift + .** (точка), чтобы их показать.
На Windows: Проводник → «Вид» → «Показать» → «Скрытые элементы».

## 2. Создать репозиторий на GitHub
github.com → **New** → имя `traffic-light-rl-app` → **Public** → **Create repository**.

## 3. Загрузить файлы (главное — перетаскивать, а не выбирать)
1. На странице репозитория нажмите **uploading an existing file**.
2. Откройте папку `traffic-light-rl-streamlit`, выделите **всё её содержимое** (Ctrl+A / Cmd+A)
   и **перетащите мышкой** в окно браузера.
   - Не нажимайте «choose your files»: это окно не умеет выбирать папки, и папка `assets` не загрузится.
   - Не перетаскивайте саму папку `traffic-light-rl-streamlit` — только её содержимое.
   - Не загружайте zip-архив целиком.
3. Дождитесь, пока все файлы появятся в списке (их около 32), и нажмите **Commit changes**.
4. Проверьте в корне репозитория: `streamlit_app.py`, `requirements.txt`, `assets/`, `.streamlit/`.

**Если папки `.streamlit` нет** (браузер пропустил скрытую папку):
**Add file → Create new file**, в имени файла наберите `.streamlit/config.toml`
(после «/» GitHub сам создаст папку), вставьте текст ниже и нажмите **Commit changes**:

```
[theme]
base = "dark"
primaryColor = "#2ed3b7"
backgroundColor = "#0f1b2e"
secondaryBackgroundColor = "#172a43"
textColor = "#f4f7fb"
```

## 4. Подключить Streamlit
1. share.streamlit.io → **Continue with GitHub** → разрешить доступ (Authorize).
2. Справа вверху **Create app** → «Deploy a public app from GitHub».
3. Repository: `ваш-логин/traffic-light-rl-app`, Branch: `main`, Main file path: `streamlit_app.py`.
4. App URL: можно задать своё имя, например `traffic-light-rl` → `traffic-light-rl.streamlit.app`.
5. **Deploy**. Первая сборка занимает 1–3 минуты.

## 5. Перед защитой
Бесплатные приложения засыпают после 12 часов без посетителей. За 10–15 минут до защиты
откройте ссылку и, если появится кнопка «Yes, get this app back up!», нажмите её.

## Если что-то не так
- **«This file does not exist»** при деплое — `streamlit_app.py` не в корне репозитория.
- **Ошибка `FileNotFoundError ... assets`** — папка `assets` не загрузилась: повторите шаг 3 перетаскиванием.
- **Светлый фон** — нет `.streamlit/config.toml`, см. шаг 3.
