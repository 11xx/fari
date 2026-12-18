CC ?= gcc
CLANG ?= clang
PREFIX ?= $(HOME)/.local
CFLAGS_BASE = -std=c11 -O2 -g -I. -isystem $(PREFIX)/include \
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
    -Wstrict-prototypes -Wmissing-prototypes -Wmissing-variable-declarations \
    -Wvla -Wundef -Wcast-qual -Wwrite-strings -Wformat=2 -Wimplicit-fallthrough
CFLAGS_STRICT = $(CFLAGS_BASE) -Werror

PKG_MPV_CFLAGS := $(shell pkg-config --cflags mpv)
PKG_MPV_LIBS := $(shell pkg-config --libs mpv)
PKG_USH_CFLAGS := $(shell PKG_CONFIG_PATH=$(PREFIX)/lib/pkgconfig pkg-config --cflags umber-shell-host umber)
PKG_USH_LIBS := $(shell PKG_CONFIG_PATH=$(PREFIX)/lib/pkgconfig pkg-config --static --libs umber-shell-host umber)
PKG_JSON_CFLAGS := $(shell pkg-config --cflags json-c)
PKG_JSON_LIBS := $(shell pkg-config --libs json-c)

.PHONY: all test install clean

all: build/tts-player build/tts-picker

build:
	mkdir -p build

build/tts-player: pcm_stream.c pcm_stream.h tts_player.c | build
	$(CC) $(CFLAGS_STRICT) $(PKG_MPV_CFLAGS) $(PKG_USH_CFLAGS) pcm_stream.c tts_player.c \
		-o $@ $(PKG_MPV_LIBS) $(PKG_USH_LIBS) -lm -ldl -lpthread

build/tts-picker: pcm_stream.c pcm_stream.h tts_picker.c | build
	$(CC) $(CFLAGS_STRICT) $(PKG_USH_CFLAGS) $(PKG_JSON_CFLAGS) pcm_stream.c tts_picker.c \
		-o $@ $(PKG_USH_LIBS) $(PKG_JSON_LIBS) -lm -ldl -lpthread

build/test_gui: pcm_stream.c pcm_stream.h test_gui.c | build
	$(CC) $(CFLAGS_STRICT) pcm_stream.c test_gui.c -o $@ -lm -lpthread

build/test_gui_asan: pcm_stream.c pcm_stream.h test_gui.c | build
	$(CLANG) $(CFLAGS_STRICT) -Wcomma -fsanitize=address,undefined -fno-omit-frame-pointer \
		pcm_stream.c test_gui.c -o $@ -lm -lpthread

test: all build/test_gui build/test_gui_asan
	TTS_PLAYER_BIN=./build/tts-player ./build/test_gui
	ASAN_OPTIONS=detect_leaks=1 ./build/test_gui_asan
	./build/tts-picker --check-headless

install: all
	mkdir -p $(PREFIX)/bin
	install -m 0755 build/tts-player $(PREFIX)/bin/tts-player
	install -m 0755 build/tts-picker $(PREFIX)/bin/tts-picker

clean:
	rm -rf build
