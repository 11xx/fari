# Install and remove the tts command, and answer for what is installed. uv owns
# the environment; these targets exist so neither the command nor the order has
# to be remembered.

UV ?= uv
TOOL := tts

.DEFAULT_GOAL := help
.PHONY: help install reinstall update uninstall test doctor status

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

install: ## Install the tts command, tracking this checkout as its source
	$(UV) tool install --editable .

reinstall: ## Replace the editable installation without upgrading dependencies
	$(UV) tool install --editable --force .

update: ## Replace the editable installation and upgrade dependencies
	$(UV) tool install --editable --force --upgrade .

uninstall: ## Stop the synthesis daemon and remove the tts command
	-$(TOOL) daemon stop
	$(UV) tool uninstall $(TOOL)

test: ## Run the test suite
	$(UV) run pytest

doctor: ## Check the interpreter, the player, and the preparation backends
	@$(TOOL) doctor

status: ## Report the resident synthesis daemon
	@$(TOOL) daemon status || true  # no daemon listening is an ordinary answer
