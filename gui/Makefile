CC ?= gcc
CLANG ?= clang
PREFIX ?= $(HOME)/.local
# The command that `make install` puts in place, for programs that start it by its path.
FARI_CLI ?= $(or $(shell uv tool dir --bin 2>/dev/null),$(HOME)/.local/bin)/fari
ROTULUS_ACTIONS = share/rotulus/actions
CFLAGS_BASE = -std=c11 -O2 -g -I. -I$(PREFIX)/include \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
    -Wstrict-prototypes -Wmissing-prototypes -Wmissing-variable-declarations \
    -Wvla -Wundef -Wcast-qual -Wwrite-strings -Wformat=2 -Wimplicit-fallthrough
CFLAGS_STRICT = $(CFLAGS_BASE) -Werror

PKG_MPV_CFLAGS := $(shell pkg-config --cflags mpv)
PKG_USH_CFLAGS := $(shell PKG_CONFIG_PATH=$(PREFIX)/lib/pkgconfig:$(HOME)/.local/lib/pkgconfig pkg-config --cflags umber-shell-host umber)
PKG_USH_LIBS := $(shell PKG_CONFIG_PATH=$(PREFIX)/lib/pkgconfig:$(HOME)/.local/lib/pkgconfig pkg-config --static --libs umber-shell-host umber)

.PHONY: all test shots install unregister clean

all: build/fari-ui

build:
	mkdir -p build

build/fari-ui: pcm_stream.c pcm_stream.h skin.c skin.h ui_layout.c ui_layout.h widgets.c widgets.h light.c light.h forget.c forget.h reading.c reading.h capture_box.c capture_box.h fari_ui.c | build
	$(CC) $(CFLAGS_STRICT) $(PKG_MPV_CFLAGS) $(PKG_USH_CFLAGS) pcm_stream.c skin.c ui_layout.c widgets.c light.c forget.c reading.c capture_box.c fari_ui.c \
		-o $@ -Wl,--as-needed $(PKG_USH_LIBS) -lm -ldl -lpthread

build/test_gui: pcm_stream.c pcm_stream.h skin.c skin.h ui_layout.c ui_layout.h widgets.c widgets.h light.c light.h forget.c forget.h reading.c reading.h capture_box.c capture_box.h test_gui.c | build
	$(CC) $(CFLAGS_STRICT) $(PKG_USH_CFLAGS) pcm_stream.c skin.c ui_layout.c widgets.c light.c forget.c reading.c capture_box.c test_gui.c \
		-o $@ -Wl,--as-needed $(PKG_USH_LIBS) -lm -lpthread

build/test_gui_asan: pcm_stream.c pcm_stream.h skin.c skin.h ui_layout.c ui_layout.h widgets.c widgets.h light.c light.h forget.c forget.h reading.c reading.h capture_box.c capture_box.h test_gui.c | build
	$(CLANG) $(CFLAGS_STRICT) -Wcomma -fsanitize=address,undefined -fno-omit-frame-pointer \
		$(PKG_USH_CFLAGS) pcm_stream.c skin.c ui_layout.c widgets.c light.c forget.c reading.c capture_box.c test_gui.c \
		-o $@ -Wl,--as-needed $(PKG_USH_LIBS) -lm -lpthread

test: all build/test_gui build/test_gui_asan
	@tmp=$$(mktemp -d /tmp/fari-test-gui-XXXXXX); \
	trap 'rm -rf "$$tmp"' EXIT; \
	mkdir -p "$$tmp/runtime" "$$tmp/data" && chmod 700 "$$tmp/runtime"; \
	FARI_DAEMON_ENABLED=0 XDG_STATE_HOME="$$tmp/state" XDG_CONFIG_HOME="$$tmp/config" XDG_CACHE_HOME="$$tmp/cache" XDG_DATA_HOME="$$tmp/data" XDG_RUNTIME_DIR="$$tmp/runtime" FARI_UI_BIN=./build/fari-ui ./build/test_gui && \
	FARI_DAEMON_ENABLED=0 XDG_STATE_HOME="$$tmp/state" XDG_CONFIG_HOME="$$tmp/config" XDG_CACHE_HOME="$$tmp/cache" XDG_DATA_HOME="$$tmp/data" XDG_RUNTIME_DIR="$$tmp/runtime" ASAN_OPTIONS=detect_leaks=1 ./build/test_gui_asan && \
	FARI_DAEMON_ENABLED=0 XDG_STATE_HOME="$$tmp/state" XDG_CONFIG_HOME="$$tmp/config" XDG_CACHE_HOME="$$tmp/cache" XDG_DATA_HOME="$$tmp/data" XDG_RUNTIME_DIR="$$tmp/runtime" ./build/fari-ui --check-headless

shots: all
	FARI_UI_BIN=./build/fari-ui ./tools/shots.sh

build/fari-ui.service: desktop/fari-ui.service.in FORCE | build
	sed 's|@PREFIX@|$(abspath $(PREFIX))|g' $< > $@

build/fari-read-aloud.json: desktop/fari-read-aloud.json.in FORCE | build
	sed 's|@FARI@|$(abspath $(FARI_CLI))|g' $< > $@

.PHONY: FORCE
FORCE:

# rotulus takes a button only from folders that nobody else can write to, whatever the umask is.
install: all build/fari-ui.service build/fari-read-aloud.json
	for d in "$(PREFIX)" "$(PREFIX)/share" "$(PREFIX)/share/rotulus" "$(PREFIX)/$(ROTULUS_ACTIONS)"; do \
		test -d "$$d" || install -d -m 0755 "$$d" || exit 1; \
	done
	install -m 0644 build/fari-read-aloud.json $(PREFIX)/$(ROTULUS_ACTIONS)/fari-read-aloud.json
	mkdir -p $(PREFIX)/libexec/fari $(PREFIX)/share/fari/fonts
	install -m 0755 build/fari-ui $(PREFIX)/libexec/fari/fari-ui
	install -m 0644 fonts/*.ttf fonts/*-OFL.txt $(PREFIX)/share/fari/fonts/
	install -Dm644 build/fari-ui.service $(PREFIX)/share/systemd/user/fari-ui.service
	install -Dm644 desktop/hyprland.lua $(PREFIX)/share/fari/hyprland.lua

unregister:
	rm -f -- "$(PREFIX)/$(ROTULUS_ACTIONS)/fari-read-aloud.json"

clean:
	rm -rf build
