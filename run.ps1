# Windows convenience: same as `make run`
docker build -t yubi-voice-audit . ; if ($?) { docker run --rm -v "${PWD}/out:/app/out" yubi-voice-audit }
