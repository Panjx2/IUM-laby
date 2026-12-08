# Lab. 8 - Jenkins z lab. 7 rozszerzony o klienta Dockera i plugin Docker Pipeline
FROM jenkins/jenkins:lts

# sam program docker (klient) z oficjalnego obrazu; demonem jest Docker hosta, dostepny
# przez gniazdo /var/run/docker.sock montowane w uruchom.sh
COPY --from=docker:29-cli /usr/local/bin/docker /usr/local/bin/docker

# plugin wybrany w lab. 7 (zadanie 5) - daje agent { docker { ... } } w pliku Jenkinsfile.
# Pliki sa pobierane z jednego, wskazanego serwera lustrzanego Jenkinsa: domyslne centrum
# aktualizacji samo wybiera serwer i gdy trafi na niedostepny, budowanie obrazu zawiesza sie
ARG PLUGINY=https://ftp.halifax.rwth-aachen.de/jenkins/plugins
RUN JENKINS_UC_DOWNLOAD_URL=$PLUGINY jenkins-plugin-cli --plugins docker-workflow
