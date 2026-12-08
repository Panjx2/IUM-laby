#!/usr/bin/env bash
# Lab. 8 - obraz agenta i Jenkins z dostepem do Dockera
set -e
cd "$(dirname "$0")"

# obraz, w ktorym dzialaja etapy pipeline'u: agent { docker { image 'pipeline-ml-ci:1.0' } }
docker build -t pipeline-ml-ci:1.0 agent
# Jenkins z klientem Dockera i pluginem Docker Pipeline
docker build -t jenkins-docker:lts jenkins

# nowy kontener zastepuje ten z lab. 7; dane zostaja na wolumenie jenkins_home, wiec konto,
# pluginy i joby sa takie same. Doszlo gniazdo Dockera hosta: Jenkins uruchamia kontenery
# agentow obok siebie, a --group-add daje uzytkownikowi jenkins grupe, do ktorej nalezy gniazdo
docker rm -f jenkins 2>/dev/null || true
docker run -d --name jenkins \
    -p 127.0.0.1:8080:8080 -p 127.0.0.1:50000:50000 \
    -v jenkins_home:/var/jenkins_home \
    -v /var/run/docker.sock:/var/run/docker.sock \
    --group-add "$(stat -c %g /var/run/docker.sock)" \
    jenkins-docker:lts
