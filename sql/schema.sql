--
-- PostgreSQL database dump
--

\restrict hs1AeFgddsJVicF6p83AbE1Xlni4EcMrCyCf8ht8AIVTjdROlM8lJcn5Lvuzoc1

-- Dumped from database version 16.15 (Ubuntu 16.15-0ubuntu0.24.04.1)
-- Dumped by pg_dump version 16.15 (Ubuntu 16.15-0ubuntu0.24.04.1)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: cleaned; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA cleaned;


--
-- Name: enriched; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA enriched;


--
-- Name: features; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA features;


--
-- Name: raw; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA raw;


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: sentences; Type: TABLE; Schema: cleaned; Owner: -
--

CREATE TABLE cleaned.sentences (
    data_id text,
    post_id text,
    text text,
    label text,
    status text,
    is_disorder bigint,
    split text,
    split_new text,
    status_v1 text
);


--
-- Name: model_scores; Type: TABLE; Schema: enriched; Owner: -
--

CREATE TABLE enriched.model_scores (
    p_anxiety double precision,
    p_depression double precision,
    p_normal double precision,
    p_suicidal double precision,
    data_id text,
    part text,
    model text,
    risk double precision
);


--
-- Name: text_stats; Type: TABLE; Schema: features; Owner: -
--

CREATE TABLE features.text_stats (
    data_id text,
    split_new text,
    status text,
    n_chars bigint,
    n_words bigint,
    share_first_person double precision,
    has_negation bigint,
    is_outlier bigint
);


--
-- Name: sentences; Type: TABLE; Schema: raw; Owner: -
--

CREATE TABLE raw.sentences (
    data_id text,
    text text,
    label text,
    split text
);


--
-- PostgreSQL database dump complete
--

\unrestrict hs1AeFgddsJVicF6p83AbE1Xlni4EcMrCyCf8ht8AIVTjdROlM8lJcn5Lvuzoc1

