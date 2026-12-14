# docker/ergo/Dockerfile - maya-ergo for AMD MI50 / MI60 (gfx906), ROCm 7.2.1 runtime.  Built by docker/ergo/build.sh,
# which stages the context: bin/maya-ergo (the gfx906 build), tools/, server/, packs/ (the HumanjavaEnterprises
# IQ2_XXS pack with model_dir /models), masks/ (the default expert mask and placement order).
ARG BASE=maya-mi50:1.1.67
FROM ${BASE}
COPY opt/ /opt/maya-ergo/
RUN chmod +x /opt/maya-ergo/entrypoint.sh /opt/maya-ergo/bin/maya-ergo && \
    python3 -c "import jinja2" && \
    ldd /opt/maya-ergo/bin/maya-ergo | (! grep "not found")
ENV LD_LIBRARY_PATH=/opt/rocm/lib \
    ERGO_PORT=8080
WORKDIR /opt/maya-ergo
EXPOSE 8080
LABEL org.opencontainers.image.title="maya-ergo" \
      org.opencontainers.image.description="Amazon Ergo (1.1T MoE) on AMD MI50 with maya's engine: OpenAI-compatible API"
ENTRYPOINT ["/opt/maya-ergo/entrypoint.sh"]
CMD ["serve"]
