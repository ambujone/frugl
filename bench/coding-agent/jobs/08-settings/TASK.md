Our app reads its settings from three places: the defaults, a file and the environment. `settings.merge.merge(base, more)` puts one dict over another, but a nested dict replaces the whole nested dict below it, so `{"mail": {"port": 25}}` loses the mail host.

- Make `merge` go into nested dicts at any depth. Other values, lists too, are replaced. A value `None` in `more` removes the key.
- Neither input may change, also not later when somebody changes the result.
- Add `from_env(env, prefix="APP_")` to `settings/env.py`. `APP_MAIL__PORT=25` becomes `{"mail": {"port": 25}}`: two underscores go one level deeper and names are lower case. A value that is valid JSON is read as JSON, any other stays a string. Variables without the prefix are left out.
- `settings.load(defaults, file, env)` in `settings/__init__.py` puts the file over the defaults and the environment over both.
