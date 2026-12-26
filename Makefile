CFLAGS ?= -O3 -std=c11 -Wall -Wextra
ifeq ($(shell uname),Linux)
LDLIBS += -ldl
endif

libstorm.so: storm.c storm.h
	$(CC) $(CFLAGS) -fPIC -shared -o $@ storm.c $(LDLIBS) -lm

.PHONY: check clean
check: libstorm.so
	python3 demo.py
	go test -v -bench . .
	CGO_ENABLED=0 go test -short .

clean:
	rm -f libstorm.so
