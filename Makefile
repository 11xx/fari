# Install and remove the tts command, and answer for what is installed. uv owns
# the environment; these targets exist so neither the command nor the order has
# to be remembered.

UV ?= uv
TOOL := tts
SYNTH_PYTHON ?= 3.12
SYNTH_ENV := $${XDG_DATA_HOME:-$$HOME/.local/share}/tts/synth

.DEFAULT_GOAL := help
.PHONY: help install reinstall update synth uninstall test doctor status

help: ## List the targets
	@bold=; dim=; reset=; \
	if [ -t 1 ] && command -v tput >/dev/null 2>&1; then \
		bold=$$(tput bold); dim=$$(tput dim); reset=$$(tput sgr0); \
	fi; \
	printf '\n  %stts%s — prepare arbitrary text and speak it with low latency\n\n' "$$bold" "$$reset"; \
	printf '  %susage:%s make <target>\n\n' "$$dim" "$$reset"; \
	grep -hE '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /|/' \
		| while IFS='|' read -r target description; do \
			printf '  %s%-11s%s %s\n' "$$bold" "$$target" "$$reset" "$$description"; \
		done; \
	printf '\n  %s%-9s%s%s\n' "$$dim" "config" "$$reset" "$${XDG_CONFIG_HOME:-$$HOME/.config}/tts/config.toml"; \
	printf '  %s%-9s%s%s\n' "$$dim" "runs" "$$reset" "$${XDG_DATA_HOME:-$$HOME/.local/share}/tts/runs"; \
	printf '  %s%-9s%s%s\n' "$$dim" "settings" "$$reset" "defaults, then that file, then TTS_<SECTION>_<KEY>, then flags"; \
	printf '  %s%-9s%s%s\n\n' "$$dim" "commands" "$$reset" "tts --help lists every command and flag beside its effective value"

install: synth ## Install the tts command, tracking this checkout as its source
	$(UV) tool install --editable .

reinstall: synth ## Replace the editable installation without upgrading dependencies
	$(UV) tool install --editable --force .

update: synth ## Replace the editable installation and upgrade dependencies
	$(UV) tool install --editable --force --upgrade .

synth: ## Build the pinned synthesis environment and fetch the Kokoro model
	$(UV) venv --quiet --allow-existing --python $(SYNTH_PYTHON) "$(SYNTH_ENV)"
	$(UV) pip sync --quiet --python "$(SYNTH_ENV)/bin/python" synth/requirements.txt
	PYTHONPATH=src "$(SYNTH_ENV)/bin/python" -m tts.synthd --fetch

uninstall: ## Stop the synthesis daemon, remove the command and its environment
	-$(TOOL) daemon stop
	$(UV) tool uninstall $(TOOL)
	rm -rf -- "$(SYNTH_ENV)"

test: ## Run the test suite
	$(UV) run pytest

doctor: ## Check the interpreter, the player, and the preparation backends
	@$(TOOL) doctor

status: ## Report the resident synthesis daemon
	@$(TOOL) daemon status || true  # no daemon listening is an ordinary answer
