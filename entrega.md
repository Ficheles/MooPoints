# Resumo de Entrega

Este trabalho apresenta a implementação de uma solução completa para identificação/classificação de vacas por visão computacional, contemplando as principais etapas de desenvolvimento, treinamento e validação do pipeline.

A arquitetura integra:

- detecção de keypoints com **YOLO Pose**;
- extração de características geométricas;
- classificação com **XGBoost**;
- disponibilização via **API FastAPI** e interface **Streamlit**.

Durante o desenvolvimento, foram criados scripts para preparação do dataset e treinamento em etapas, além de ajustes no fluxo de treino e inferência para garantir consistência entre preparação dos dados, treinamento dos modelos e uso em produção.

O processo de treinamento considerou a geração de features geométricas a partir dos keypoints e o treinamento supervisionado do classificador, com artefatos finais prontos para uso no sistema de predição.

## Ressalva sobre os dados

Os datasets de imagens (original e anotado) **não foram versionados no repositório** devido ao grande volume de arquivos/fotos.

Para reproduzir corretamente os experimentos e resultados, é obrigatório realizar o download dos datasets pelos links abaixo e incluí-los na estrutura esperada do projeto.

## Links do projeto e dos datasets

- Projeto hospedado: https://huggingface.co/spaces/ronenfilho/cow-classifier
- Repositório do projeto: https://github.com/Ficheles/moopoints
- Dataset original: https://drive.google.com/drive/folders/1i3JTjED8r_8qseQfNTQgOxSR5X68kpPD
- Dataset anotado: https://drive.google.com/drive/folders/1xfU7Yl_DH9hYd36IT5RfJ1Quhm8ijZr8

## Integrantes

- Rafael Fideles
- Ronen Filho