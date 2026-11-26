use pretty_assertions::assert_eq;
use syn::ReturnType;

use super::docstring::BootstrapDocstring;

#[test]
fn test_docstring_description_from_attrs() {
    let name = "fake_name".to_string();
    let attrs = vec![];
    let output = ReturnType::Default;
    let path = None;
    let features = vec!["feature_1".to_string(), "feature_2".to_string()];

    let result = BootstrapDocstring::from_attrs(&name, attrs, &output, path, features);

    let docstring = result.expect("from_attrs failed");
    let description = docstring.description.unwrap();

    assert_eq!(
        description,
        "Required features: `feature_1`, `feature_2`".to_string()
    );
}

fn supporting_elements(output: ReturnType) -> String {
    let name = "fake_name".to_string();
    let docstring = BootstrapDocstring::from_attrs(&name, vec![], &output, None, vec![])
        .expect("from_attrs failed");
    docstring.description.unwrap()
}

#[test]
fn test_docstring_supporting_elements_transformation() {
    let output: ReturnType = syn::parse_quote! {
        -> Fallible<Transformation<VectorDomain<AtomDomain<T>>, SymmetricDistance, AtomDomain<T>, AbsoluteDistance<T>>>
    };

    assert_eq!(
        supporting_elements(output),
        "**Supporting Elements:**\n\n\
        * Input Domain:   `VectorDomain<AtomDomain<T>>`\n\
        * Output Domain:  `AtomDomain<T>`\n\
        * Input Metric:   `SymmetricDistance`\n\
        * Output Metric:  `AbsoluteDistance<T>`"
            .to_string()
    );
}

#[test]
fn test_docstring_supporting_elements_measurement() {
    let output: ReturnType = syn::parse_quote! {
        -> Fallible<Measurement<AtomDomain<T>, AbsoluteDistance<T>, MaxDivergence, T>>
    };

    assert_eq!(
        supporting_elements(output),
        "**Supporting Elements:**\n\n\
        * Input Domain:   `AtomDomain<T>`\n\
        * Output Type:    `T`\n\
        * Input Metric:   `AbsoluteDistance<T>`\n\
        * Output Measure: `MaxDivergence`"
            .to_string()
    );
}
