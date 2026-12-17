# Как задеплоить демо на Vercel (≈10 минут)

Вам понадобятся аккаунт на GitHub и браузер. Ничего устанавливать не нужно.

## Шаг 1. Распаковать архив
Распакуйте `traffic-light-rl-demo.zip`. Внутри папка `traffic-light-rl-demo` с файлами
`index.html`, `README.md` и папками `css`, `js`, `data`, `sumo`.

## Шаг 2. Создать репозиторий на GitHub
1. Зайдите на github.com → кнопка **New** (или «+» → **New repository**).
2. Repository name: `traffic-light-rl` (латиницей, без пробелов).
3. Выберите **Public**. Галочки README/.gitignore **не** ставьте.
4. Нажмите **Create repository**.

## Шаг 3. Загрузить файлы
1. На странице нового репозитория нажмите ссылку **uploading an existing file**.
2. Откройте распакованную папку `traffic-light-rl-demo`, выделите **всё её содержимое**
   (файлы и папки `css`, `js`, `data`, `sumo`) и перетащите в окно браузера.
   Важно: перетаскивать содержимое папки, а не саму папку, чтобы `index.html` оказался в корне.
3. Дождитесь, пока загрузятся все файлы, внизу нажмите **Commit changes**.
4. Проверьте: в корне репозитория должен быть виден `index.html`.

## Шаг 4. Подключить Vercel
1. Зайдите на vercel.com → **Sign Up** → **Continue with GitHub** (бесплатный план Hobby).
2. **Add New… → Project**.
3. В списке найдите `traffic-light-rl` → **Import**.
   Если репозитория нет в списке: **Adjust GitHub App Permissions** → дайте доступ к этому репозиторию.
4. Настройки:
   - Framework Preset: **Other**
   - Root Directory: оставить `./`
   - Build Command и Output Directory: оставить пустыми
5. Нажмите **Deploy**. Через ~30 секунд появится ссылка вида `traffic-light-rl.vercel.app`
   (если имя занято, Vercel добавит к нему буквы — ссылку видно на странице проекта).

## Шаг 5. Проверить
Откройте ссылку: должна появиться анимация перекрёстка Абая–Сейфуллина, кнопки сценариев
и внизу блок «Train an agent in your browser».

## Как обновлять
Любое изменение файлов в репозитории (Add file → Upload files → Commit) Vercel
автоматически публикует заново за ~30 секунд.

## Если что-то не так
- **Пустая страница или «Could not load the SUMO recordings»** — `index.html` не в корне
  репозитория (загрузили папку целиком). Перезагрузите файлы так, чтобы `index.html` был в корне,
  или в Vercel: Settings → General → Root Directory → укажите папку.
- **404 NOT_FOUND** — то же самое: Vercel не видит `index.html` в корне.
