# Install and remove the tts command, and answer for what is installed. uv owns
# the environment; these targets exist so neither the command nor the order has
# to be remembered.

UV ?= uv
TOOL := tts
SYNTH_PYTHON ?= 3.12
SYNTH_ENV := $${XDG_DATA_HOME:-$$HOME/.local/share}/tts/synth
SYNTH_ARCHIVE ?= $(SYNTH_ENV)-archive
SETUP := ORT_DISABLE_TELEMETRY=1 PYTHONPATH=src UV="$(UV)" python3 -m tts.setup

.DEFAULT_GOAL := help
.PHONY: help install reinstall update synth synth-repair synth-rollback uninstall test doctor status gui test-gui install-gui clean-gui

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

synth: ## Stage, verify and activate the pinned synthesis runtime
	$(SETUP) install --python "$(SYNTH_PYTHON)" --archive "$(SYNTH_ARCHIVE)"

synth-repair: ## Rebuild offline from verified local archives
	$(SETUP) repair --python "$(SYNTH_PYTHON)" --archive "$(SYNTH_ARCHIVE)"

synth-rollback: ## Validate and restore the previous synthesis runtime
	$(SETUP) rollback

uninstall: ## Stop the synthesis daemon, remove the command and its environment
	-$(TOOL) daemon stop
	$(UV) tool uninstall $(TOOL)
	rm -rf -- "$(SYNTH_ENV)" "$(SYNTH_ENV).previous"

test: ## Run the test suite
	$(UV) run pytest

doctor: ## Check the interpreter, the player, and the preparation backends
	@$(TOOL) doctor

status: ## Report the resident synthesis daemon
	@$(TOOL) daemon status || true  # no daemon listening is an ordinary answer

gui: ## Build optional C11 desktop UI binaries (tts-player, tts-picker)
	$(MAKE) -C gui all

test-gui: ## Build and verify optional C11 desktop UI binaries
	$(MAKE) -C gui test

install-gui: ## Install optional C11 desktop UI binaries into ~/.local/bin
	$(MAKE) -C gui install

clean-gui: ## Remove optional desktop UI build artifacts
	$(MAKE) -C gui clean
