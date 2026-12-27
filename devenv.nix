{
  pkgs,
  lib,
  config,
  inputs,
  ...
}:

{
  languages.python = {
    enable = true;
    venv.enable = true;
    uv = {
      enable = true;
    };
  };

  git-hooks.hooks = {
    ruff.enable = true;
  };
}
